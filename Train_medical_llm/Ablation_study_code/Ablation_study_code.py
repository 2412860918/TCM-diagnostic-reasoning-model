import os
import torch
import re
import requests  # keep if your environment uses it elsewhere
from datasets import load_dataset, Dataset
from sklearn.model_selection import train_test_split
from typing import List, Tuple, Dict, Any
from transformers import AutoModelForCausalLM, AutoTokenizer
from sentence_transformers import CrossEncoder
from trl import GRPOConfig, GRPOTrainer
from unsloth import FastLanguageModel, PatchFastRL, is_bfloat16_supported
import traceback
import math

# ============================================================
# ✅ IMPORTANT: Force Hugging Face Hub into offline mode
# ============================================================
os.environ["HF_HUB_OFFLINE"] = "1"
print("Hugging Face Hub offline mode is ENABLED.")

# ============================================================
# ✅ Global reward helper models (initialized in main)
# ============================================================
ppl_calculator = None
sim_model = None


# ============================================================
# ✅ Perplexity Calculator
# ============================================================
class PerplexityCalculator:
    def __init__(self, model_name="gpt2-chinese-cluecorpussmall", device="cuda"):
        local_perplexity_model_path = model_name

        print(f"正在加载困惑度计算模型: {local_perplexity_model_path}...")

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(
                local_perplexity_model_path,
                local_files_only=True
            )
        except Exception as e:
            print(f"❌ Error loading perplexity model Tokenizer from '{local_perplexity_model_path}': {e}")
            traceback.print_exc()
            raise

        self.device = device

        # Ensure tokenizer.pad_token is set for batch processing
        if self.tokenizer.pad_token is None:
            if self.tokenizer.eos_token:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            else:
                self.tokenizer.add_special_tokens({'pad_token': '<|pad|>'})

        try:
            self.model = AutoModelForCausalLM.from_pretrained(
                local_perplexity_model_path,
                local_files_only=True
            ).to(self.device)
        except Exception as e:
            print(f"❌ Error loading perplexity model from '{local_perplexity_model_path}': {e}")
            traceback.print_exc()
            raise

        # Resize token embeddings if needed
        if len(self.tokenizer) > self.model.get_input_embeddings().weight.shape[0]:
            print(
                f"Resizing perplexity model embeddings from "
                f"{self.model.get_input_embeddings().weight.shape[0]} to {len(self.tokenizer)}..."
            )
            try:
                self.model.resize_token_embeddings(len(self.tokenizer))
            except Exception as e:
                print(f"警告：无法调整困惑度模型的词嵌入大小：{e}")
                traceback.print_exc()

        self.model.eval()
        print("困惑度模型加载完成。")

    def calculate(self, texts: List[str], batch_size=8) -> List[float]:
        perplexities_with_indices = []
        device = self.device

        for i in range(0, len(texts), batch_size):
            batch_slice = texts[i:i + batch_size]
            valid_batch = [t for t in batch_slice if t is not None and t.strip()]
            original_indices_in_full_list = [
                i + j for j, t in enumerate(batch_slice) if t is not None and t.strip()
            ]

            if not valid_batch:
                for j in range(len(batch_slice)):
                    perplexities_with_indices.append((i + j, 10000.0))
                continue

            try:
                max_model_length = getattr(self.model.config, "max_position_embeddings", 512)
                truncation_max_length = min(200, max_model_length)

                encodings = self.tokenizer(
                    valid_batch,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=truncation_max_length
                ).to(device)

                input_ids = encodings.input_ids
                attention_mask = encodings.attention_mask

                with torch.no_grad():
                    outputs = self.model(
                        input_ids,
                        attention_mask=attention_mask,
                        labels=input_ids
                    )

                loss = outputs.loss
                if torch.isnan(loss) or torch.isinf(loss) or (loss.item() > 1000 and loss.item() != float('inf')):
                    print(f"警告：困惑度计算中出现异常 Loss ({loss.item():.2f})，为该批次赋予高困惑度。")
                    batch_perplexity = 10000.0
                else:
                    batch_perplexity = torch.exp(loss).item()

                for original_idx in original_indices_in_full_list:
                    perplexities_with_indices.append((original_idx, batch_perplexity))

            except Exception as e:
                print(f"计算困惑度时发生错误: {str(e)}")
                for original_idx in original_indices_in_full_list:
                    perplexities_with_indices.append((original_idx, 10000.0))
                traceback.print_exc()

        final_perplexities = [10000.0] * len(texts)
        for original_idx, p in perplexities_with_indices:
            if 0 <= original_idx < len(final_perplexities):
                final_perplexities[original_idx] = p

        return final_perplexities


# ============================================================
# ✅ Unsloth Patch
# ============================================================
def apply_unsloth_patch():
    print("🦥 Unsloth: Will patch your computer to enable 2x faster free finetuning.")
    print("🦥 Unsloth Zoo will now patch everything to make training faster!")
    PatchFastRL("GRPO", FastLanguageModel)


# ============================================================
# ✅ Model Loading
# ============================================================
def load_model_and_tokenizer(max_seq_length=1024, lora_rank=64):
    model_source_path = "your_base_model_path_or_name_here"

    print(f"Loading your_base_model and tokenizer from: {model_source_path}")
    try:
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=model_source_path,
            max_seq_length=max_seq_length,
            load_in_4bit=True,
            max_lora_rank=lora_rank,
            gpu_memory_utilization=0.5
        )
        print("Base model and tokenizer loaded.")
    except Exception as e:
        print(f"❌ Error loading base model from '{model_source_path}': {e}")
        traceback.print_exc()
        raise

    print("Applying PEFT / LoRA adapter...")
    model = FastLanguageModel.get_peft_model(
        model,
        r=lora_rank,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        lora_alpha=lora_rank,
        use_gradient_checkpointing="unsloth",
        random_state=3407,
    )
    print("Model and Tokenizer loaded and PEFT applied.")
    return model, tokenizer


# ============================================================
# ✅ Data Preparation
# ============================================================
SYSTEM_PROMPT = """
你是一名资深的中医专家，根据患者的主诉和诊断，运用中医理论进行详细的辨证论治，并给出具体的处方。请严格遵循以下格式进行详细的回应，回答中必须包含完整的<reasoning>和<answer>两个标签，且 <reasoning> 必须在 <answer> 之前。每个标签内部必须包含详细且非空的内容：
<reasoning>
...
</reasoning>
<answer>
...
</answer>
"""

def get_medical_dataset(file_path: str) -> Tuple[Dataset, Dataset, Dataset] | Tuple[None, None, None]:
    print(f"正在从 '{file_path}' 加载数据...")

    try:
        raw_dataset = load_dataset("json", data_files=file_path, split="train")
        print(f"数据加载完成，共 {len(raw_dataset)} 条。")
    except FileNotFoundError:
        print(f"❌ 文件未找到！请确保文件 '{file_path}' 存在于容器内。")
        traceback.print_exc()
        return None, None, None
    except Exception as e:
        print(f"加载数据失败，请检查文件路径和JSON格式。错误信息: {e}")
        traceback.print_exc()
        return None, None, None

    df = raw_dataset.to_pandas()

    print("正在划分为训练集(80%)、验证集(10%)和测试集(10%)...")

    if len(df) < 10:
        train_df = df
        eval_df = df.copy()
        test_df = df.copy()
    else:
        train_df, temp_df = train_test_split(df, test_size=0.2, random_state=42)
        eval_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=42)

    print(f"划分完成 -> 训练集: {len(train_df)}, 验证集: {len(eval_df)}, 测试集: {len(test_df)}")

    train_dataset = Dataset.from_pandas(train_df)
    eval_dataset = Dataset.from_pandas(eval_df)
    test_dataset = Dataset.from_pandas(test_df)

    def map_fn(example):
        question = example.get('Question', None)
        response = example.get('Response', None)
        if question is None or response is None:
            return None

        return {
            'prompt': [
                {'role': 'system', 'content': SYSTEM_PROMPT},
                {'role': 'user', 'content': question}
            ],
            'answer': response,
            'question': question
        }

    cols_to_remove_candidates = ['Question', 'Complex_CoT', 'Response', '__index_level_0__', 'index']
    cols_to_remove_train = [col for col in cols_to_remove_candidates if col in train_dataset.column_names]
    cols_to_remove_eval = [col for col in cols_to_remove_candidates if col in eval_dataset.column_names]
    cols_to_remove_test = [col for col in cols_to_remove_candidates if col in test_dataset.column_names]

    print("格式化训练集...")
    train_dataset = train_dataset.map(map_fn, remove_columns=cols_to_remove_train).filter(lambda x: x is not None)
    print("格式化验证集...")
    eval_dataset = eval_dataset.map(map_fn, remove_columns=cols_to_remove_eval).filter(lambda x: x is not None)
    print("格式化测试集...")
    test_dataset = test_dataset.map(map_fn, remove_columns=cols_to_remove_test).filter(lambda x: x is not None)

    print(f"格式化后 -> 训练集: {len(train_dataset)}, 验证集: {len(eval_dataset)}, 测试集: {len(test_dataset)}")

    if len(train_dataset) == 0:
        print("❌ 错误：格式化后训练集为空，请检查数据文件格式和 map_fn 函数的逻辑！")
        return None, None, None

    print("\n✅ 数据集准备就绪！")
    return train_dataset, eval_dataset, test_dataset


# ============================================================
# ✅ Reward Functions (Ablation-ready)
#    只需要注释/取消注释下面 4 个开关即可
# ============================================================

# -------------------------------
# 1) 消融开关
# -------------------------------
ENABLE_PRESCRIPTION = True   # 处方一致性
# ENABLE_PRESCRIPTION = False  # 消融：移除处方一致性

ENABLE_SEMANTIC = True       # 语义一致性
# ENABLE_SEMANTIC = False     # 消融：移除语义一致性

ENABLE_PPL = True            # 语言可读性（困惑度）
# ENABLE_PPL = False          # 消融：移除语言可读性

ENABLE_TAG = True            # 结构规范性（标签）
# ENABLE_TAG = False          # 消融：移除结构规范性


# -------------------------------
# 2) 基础权重（完整模型）
# -------------------------------
BASE_WEIGHTS = {
    'prescription': 0.4,
    'semantic':    0.3,
    'ppl':         0.2,
    'tag':         0.1,
}


# -------------------------------
# 3) 处方一致性（快速匹配版本）
# -------------------------------
def standardize_herb_name(name: str) -> str:
    return re.sub(r'^(生|炒|炙|北|南|制|酒|蜜|鲜)', '', name)

def normalize_unit(unit: str) -> str:
    unit_map = {
        '克': 'g', 'g': 'g', '毫升': 'ml', 'ml': 'ml',
        '粒': '粒', '枚': '枚', '片': '片',
        '钱': '钱', '付': '付', '滴': '滴', '袋': '袋',
        '匙': '匙', '贴': '贴'
    }
    return unit_map.get(unit.strip(), unit.strip())

def extract_prescription_items_for_reward(text: str) -> List[Tuple[str, str]]:
    if not isinstance(text, str) or not text.strip():
        return []
    pattern = r'([一-龥]{2,8})\s*(\d+(?:\.\d+)?)(\s*(g|克|ml|毫升|片|粒|枚|钱|付|袋|滴|匙|贴)?)'
    matches = re.findall(pattern, text)
    items = []
    for m in matches:
        herb = standardize_herb_name(m[0])
        dose = f"{m[1]}{normalize_unit(m[3])}".strip()
        if herb:
            items.append((herb, dose))
    return items

def prescription_score_fast(pred: str, ref: str) -> float:
    pred_items = set(extract_prescription_items_for_reward(pred))
    ref_items  = set(extract_prescription_items_for_reward(ref))

    pred_herbs = {h for h, _ in pred_items}
    ref_herbs  = {h for h, _ in ref_items}

    if not ref_herbs:
        return 0.0

    return len(pred_herbs & ref_herbs) / len(ref_herbs)


# -------------------------------
# 4) 结构规范性（标签评分）
# -------------------------------
def tag_score_simple(txt: str) -> float:
    reasoning_open  = '<reasoning>' in txt
    reasoning_close = '</reasoning>' in txt
    answer_open     = '<answer>' in txt
    answer_close    = '</answer>' in txt
    reasoning_before_answer = (
        txt.find('<reasoning>') < txt.find('<answer>')
        if reasoning_open and answer_open else False
    )

    score = 0.0
    if reasoning_open: score += 0.2
    if reasoning_close: score += 0.2
    if answer_open: score += 0.2
    if answer_close: score += 0.2
    if reasoning_before_answer: score += 0.2
    return score


# -------------------------------
# 5) Combined Reward (single entry)
# -------------------------------
def combined_reward_func(
    prompts: List[List[Dict[str, str]]],
    completions: List[List[Dict[str, str]]],
    answers:   List[str] = None,
    answer:    List[str] = None,
    **kwargs
) -> List[float]:

    global ppl_calculator, sim_model

    if answers is None:
        answers = answer

    # completions -> texts
    texts = []
    for c in completions:
        if isinstance(c, list) and len(c) > 0 and isinstance(c[0], dict):
            texts.append(c[0].get('content', ''))
        elif isinstance(c, dict):
            texts.append(c.get('generated_text', ''))
        else:
            raise ValueError(f"无法解析 completion 格式: {c}")

    # -------- 处方一致性 --------
    pres_scores = None
    if ENABLE_PRESCRIPTION:
        pres_scores = []
        for pred, ref in zip(texts, answers):
            try:
                pres_scores.append(prescription_score_fast(pred, ref))
            except Exception:
                pres_scores.append(0.0)

    # -------- 语义一致性 --------
    sim_scores = None
    if ENABLE_SEMANTIC:
        sim_scores = sim_model.predict(list(zip(texts, answers)))
        sim_scores = [(float(s) + 1) / 2 for s in sim_scores]

    # -------- 语言可读性（PPL）--------
    ppl_scores = None
    if ENABLE_PPL:
        ppl_values = ppl_calculator.calculate(texts)
        ppl_scores = [1.0 / (1.0 + math.log(pv + 1)) for pv in ppl_values]

    # -------- 结构规范性 --------
    tag_scores = None
    if ENABLE_TAG:
        tag_scores = [tag_score_simple(t) for t in texts]

    # raw_scores (only active)
    raw_scores = {}
    if ENABLE_PRESCRIPTION:
        raw_scores['prescription'] = torch.tensor(pres_scores, dtype=torch.float32)
    if ENABLE_SEMANTIC:
        raw_scores['semantic']     = torch.tensor(sim_scores,  dtype=torch.float32)
    if ENABLE_PPL:
        raw_scores['ppl']          = torch.tensor(ppl_scores,  dtype=torch.float32)
    if ENABLE_TAG:
        raw_scores['tag']          = torch.tensor(tag_scores,  dtype=torch.float32)

    active_keys = list(raw_scores.keys())
    if len(active_keys) == 0:
        return [0.0] * len(texts)

    # Z-score normalize per component
    normed_list = []
    for k in active_keys:
        s = raw_scores[k]
        std = s.std()
        if std > 1e-3:
            s = (s - s.mean()) / (std + 1e-8)
        normed_list.append(s)

    normed_tensor = torch.stack(normed_list, dim=0)

    # renormalize weights over active components
    base_w = torch.tensor([BASE_WEIGHTS[k] for k in active_keys], dtype=torch.float32)
    w_sum = float(base_w.sum().item())
    if w_sum <= 0:
        base_w = torch.ones_like(base_w)
        w_sum = float(base_w.sum().item())

    norm_w = (base_w / w_sum).unsqueeze(1)

    combined = (norm_w * normed_tensor).sum(dim=0)
    return combined.tolist()


# ============================================================
# ✅ Training Configuration
# ============================================================
def configure_training(model, tokenizer, train_dataset, eval_dataset):
    local_output_dir_name = "your_base_model-GRPO-CMM_trained_checkpoints"

    per_device_train_batch_size = 1
    gradient_accumulation_steps = 2
    total_steps = 1000
    num_checkpoints = 10

    training_args = GRPOConfig(
        use_vllm=False,
        learning_rate=5e-6,
        adam_beta1=0.9,
        adam_beta2=0.99,
        weight_decay=0.1,
        warmup_ratio=0.1,
        lr_scheduler_type="cosine",
        optim="adamw_8bit",
        logging_steps=1,
        bf16=is_bfloat16_supported(),
        fp16=not is_bfloat16_supported(),
        per_device_train_batch_size=per_device_train_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        num_generations=2,
        max_prompt_length=512,
        max_completion_length=512,
        max_steps=total_steps,
        save_steps=int(total_steps // num_checkpoints),
        max_grad_norm=0.1,
        report_to="none",
        output_dir=os.path.join("/app", local_output_dir_name),
        save_strategy="steps",
        hub_model_id=local_output_dir_name,
        push_to_hub=False,
    )

    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=[combined_reward_func],
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
    )
    return trainer


# ============================================================
# ✅ Main
# ============================================================
def main():
    global ppl_calculator, sim_model

    # Device
    if torch.cuda.is_available():
        device = "cuda"
        print("CUDA available. Using GPU.")
        try:
            print(f"GPU Name: {torch.cuda.get_device_name(0)}")
        except Exception as e:
            print(f"Could not get GPU name: {e}")
    else:
        device = "cpu"
        print("CUDA not available. Using CPU.")

    # Patch
    apply_unsloth_patch()

    # Load base model + LoRA
    try:
        model, tokenizer = load_model_and_tokenizer()
        print("Model and tokenizer loaded successfully.")
    except Exception as e:
        print(f"❌ Fatal Error during model loading: {e}")
        return

    # Dataset
    dataset_path = "/app/data.json"
    try:
        train_dataset, eval_dataset, test_dataset = get_medical_dataset(dataset_path)
    except Exception as e:
        print(f"❌ Fatal Error during dataset loading: {e}")
        return

    if train_dataset is None or len(train_dataset) == 0:
        print("Dataset loading failed or empty training set. Exiting.")
        return

    # Init reward helper models
    try:
        ppl_calculator = PerplexityCalculator(
            model_name="gpt2-chinese-cluecorpussmall",
            device=device
        )
        print("Perplexity calculator initialized.")
    except Exception as e:
        print(f"❌ Fatal Error initializing PerplexityCalculator: {e}")
        return

    try:
        sim_model = CrossEncoder(
            "BAAIbge-reranker-large",
            device=device
        )
        print("Semantic similarity model initialized.")
    except Exception as e:
        print(f"❌ Fatal Error initializing CrossEncoder: {e}")
        traceback.print_exc()
        return

    # Trainer
    try:
        trainer = configure_training(model, tokenizer, train_dataset, eval_dataset)
        print("Trainer configured successfully.")
    except Exception as e:
        print(f"❌ Fatal Error configuring Trainer: {e}")
        traceback.print_exc()
        return

    # Train
    print("\n--- Starting Training ---")
    try:
        trainer.train()
        print("\n✅ Training finished successfully!")
        print(f"Checkpoints saved to: {trainer.args.output_dir}")
    except Exception as e:
        if "CUDA out of memory" in str(e):
            print(f"\n❌ Training failed: Out Of Memory Error: {e}")
        else:
            print(f"\n❌ Training failed: An unexpected error occurred: {e}")
        traceback.print_exc()


if __name__ == "__main__":
    main()
