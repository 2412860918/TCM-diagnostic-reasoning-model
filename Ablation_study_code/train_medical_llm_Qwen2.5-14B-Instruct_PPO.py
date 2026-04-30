# ============================================================
# PPO Ablation Experiment Script
# ============================================================
# This script is adapted from the GRPO training pipeline.
# It is used for the comparative ablation experiment between
# GRPO and PPO under the same base model, dataset, prompt template,
# and multi-dimensional reward function.
#
# Main differences from the GRPO version:
#   1. GRPOTrainer is replaced by PPOTrainer.
#   2. A reference model and a value head are introduced for PPO.
#   3. The model first generates responses, then receives scalar
#      rewards from the same multi-dimensional reward function.
#   4. PPO updates are performed by ppo_trainer.step().
#
# Note:
#   Different TRL versions have slightly different PPOTrainer APIs.
#   This code follows the commonly used TRL PPO workflow:
#       query -> response -> reward -> ppo_trainer.step()
# ============================================================

import os
import re
import math
import traceback
from typing import List, Tuple, Dict, Any

import torch
from datasets import load_dataset, Dataset
from sklearn.model_selection import train_test_split
from transformers import AutoModelForCausalLM, AutoTokenizer
from sentence_transformers import CrossEncoder

from trl import (
    PPOConfig,
    PPOTrainer,
    AutoModelForCausalLMWithValueHead,
    create_reference_model,
)

# Optional Unsloth import.
# If your local PPO environment does not support Unsloth PPO patch,
# the code will continue without it.
try:
    from unsloth import PatchFastRL
except Exception:
    PatchFastRL = None


# ============================================================
# Offline setting
# ============================================================
os.environ["HF_HUB_OFFLINE"] = "1"
print("Hugging Face Hub offline mode is ENABLED.")


# ============================================================
# Global paths
# ============================================================
BASE_MODEL_PATH = "/app/Qwen2.5-14B-Instruct"
DATASET_PATH = "/app/data.json"
PERPLEXITY_MODEL_PATH = "gpt2-chinese-cluecorpussmall"
CROSS_ENCODER_PATH = "BAAIbge-reranker-large"
OUTPUT_DIR = "/app/Qwen2.5-14B-Instruct-PPO-CMM_trained_checkpoints"


# ============================================================
# Reward weights
# ============================================================
# Default setting used in the main PPO ablation experiment:
#   prescription reward = 0.4
#   semantic reward     = 0.3
#   perplexity reward   = 0.2
#   tag format reward   = 0.1
#
# For reward-weight sensitivity analysis, users can manually
# modify the following four values. The sum of the weights is
# recommended to be 1.0.
#
# Example settings:
#   Setting 1: 0.4 / 0.3 / 0.2 / 0.1
#   Setting 2: 0.5 / 0.2 / 0.2 / 0.1
#   Setting 3: 0.3 / 0.4 / 0.2 / 0.1
#   Setting 4: 0.3 / 0.3 / 0.3 / 0.1
# ============================================================

WEIGHTS = {
    "prescription": 0.4,
    "semantic": 0.3,
    "ppl": 0.2,
    "tag": 0.1,
}


# ============================================================
# System prompt
# ============================================================
SYSTEM_PROMPT = """
你是一名资深中医专家。无论任何情况，都必须严格按照下面的中文结构和小写 XML 标签输出：

<reasoning>
推理过程：
证型：（先根据症状、脉象、舌象等说明辨证思路，给出证型名称）
治法：（根据证型说明治则治法，如“温补心肾，活血通络”等）
方剂：（说明拟选方剂及其理论依据，可以提及经典出处或加减思路）
处方：（详细写出处方组成及配伍理由，可以分句说明关键药物的作用）
</reasoning>

<answer>
答案：
证型：（只给出最后确定的证型名称）
治法：（简要概括最终采用的治法）
方剂：（给出最后选定的方剂名称）
处方：（给出具体处方组成及剂量，用完整句子表述）
</answer>

必须遵守以下约束：
1. 只允许使用 <reasoning> 和 <answer> 这两个标签，并且顺序固定：先 <reasoning> 再 <answer>。
2. <reasoning> 中要对“证型、治法、方剂、处方”逐项做推理说明，不能留空，不能用模板占位。
3. <answer> 中要对“证型、治法、方剂、处方”给出最终结论，必须与推理过程自洽。
4. 每一行开头的提示语“推理过程：”“证型：”“治法：”“方剂：”“处方：”“答案：”必须原样保留，不能更改、不能省略。
5. 不得在标签外输出多余内容，不得使用省略号“……”或“...”代替具体内容。
6. 即使病例信息不完全，也要根据中医理论给出合理推测，并完整填写四项内容。

示例（只演示格式，不要抄写内容）：
<reasoning>
推理过程：
证型：……
治法：……
方剂：……
处方：……
</reasoning>
<answer>
答案：
证型：……
治法：……
方剂：……
处方：……
</answer>
"""


# ============================================================
# Perplexity calculator
# ============================================================
class PerplexityCalculator:
    def __init__(self, model_name: str = PERPLEXITY_MODEL_PATH, device: str = "cuda"):
        self.device = device
        self.model_name = model_name

        print(f"正在加载困惑度计算模型: {model_name}...")

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_name,
                local_files_only=True,
                trust_remote_code=True,
            )
        except Exception as e:
            print(f"❌ Error loading perplexity tokenizer from '{model_name}': {e}")
            traceback.print_exc()
            raise

        if self.tokenizer.pad_token is None:
            if self.tokenizer.eos_token is not None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            else:
                self.tokenizer.add_special_tokens({"pad_token": "<|pad|>"})

        try:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                local_files_only=True,
                trust_remote_code=True,
            ).to(self.device)
        except Exception as e:
            print(f"❌ Error loading perplexity model from '{model_name}': {e}")
            traceback.print_exc()
            raise

        if len(self.tokenizer) > self.model.get_input_embeddings().weight.shape[0]:
            print("Resizing perplexity model embeddings to match tokenizer size...")
            self.model.resize_token_embeddings(len(self.tokenizer))

        self.model.eval()
        print("困惑度模型加载完成。")

    def calculate(self, texts: List[str], batch_size: int = 8) -> List[float]:
        """
        Calculate perplexity for a list of texts. Lower is better.
        Empty or invalid text receives a high perplexity penalty.
        """
        final_perplexities = [10000.0] * len(texts)

        for start in range(0, len(texts), batch_size):
            batch_texts = texts[start:start + batch_size]
            valid_texts = []
            valid_indices = []

            for idx, text in enumerate(batch_texts):
                full_idx = start + idx
                if text is not None and str(text).strip():
                    valid_texts.append(str(text))
                    valid_indices.append(full_idx)

            if not valid_texts:
                continue

            try:
                max_model_length = getattr(self.model.config, "max_position_embeddings", 512)
                truncation_max_length = min(200, max_model_length)

                encodings = self.tokenizer(
                    valid_texts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=truncation_max_length,
                ).to(self.device)

                with torch.no_grad():
                    outputs = self.model(
                        input_ids=encodings.input_ids,
                        attention_mask=encodings.attention_mask,
                        labels=encodings.input_ids,
                    )

                loss = outputs.loss

                if torch.isnan(loss) or torch.isinf(loss) or loss.item() > 1000:
                    batch_ppl = 10000.0
                else:
                    batch_ppl = torch.exp(loss).item()

                for original_idx in valid_indices:
                    final_perplexities[original_idx] = batch_ppl

            except Exception as e:
                print(f"计算困惑度时发生错误: {e}")
                traceback.print_exc()
                for original_idx in valid_indices:
                    final_perplexities[original_idx] = 10000.0

        return final_perplexities


# ============================================================
# Dataset preparation
# ============================================================
def get_medical_dataset(file_path: str) -> Tuple[Dataset, Dataset, Dataset] | Tuple[None, None, None]:
    """
    Load, format, and split Chinese medical data from a local JSON file.
    Required fields:
        Question
        Response
    Optional field:
        Complex_CoT
    """
    print(f"正在从 '{file_path}' 加载数据...")

    try:
        raw_dataset = load_dataset("json", data_files=file_path, split="train")
        print(f"数据加载完成，共 {len(raw_dataset)} 条。")
    except FileNotFoundError:
        print(f"❌ 文件未找到: {file_path}")
        traceback.print_exc()
        return None, None, None
    except Exception as e:
        print(f"加载数据失败，请检查文件路径和 JSON 格式。错误信息: {e}")
        traceback.print_exc()
        return None, None, None

    df = raw_dataset.to_pandas()

    print("正在划分为训练集(80%)、验证集(10%)和测试集(10%)...")

    if len(df) < 10:
        print("警告：数据量太少，无法有效划分。将复制数据作为验证集和测试集。")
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
        question = example.get("Question", None)
        response = example.get("Response", None)

        if question is None or response is None:
            return {
                "prompt": None,
                "answer": None,
                "question": None,
            }

        return {
            "prompt": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": question},
            ],
            "answer": response,
            "question": question,
        }

    cols_to_remove_candidates = ["Question", "Complex_CoT", "Response", "__index_level_0__", "index"]

    def process_split(ds: Dataset, name: str) -> Dataset:
        cols_to_remove = [c for c in cols_to_remove_candidates if c in ds.column_names]
        print(f"格式化{name}...")
        ds = ds.map(map_fn, remove_columns=cols_to_remove)
        ds = ds.filter(lambda x: x["prompt"] is not None and x["answer"] is not None)
        return ds

    train_dataset = process_split(train_dataset, "训练集")
    eval_dataset = process_split(eval_dataset, "验证集")
    test_dataset = process_split(test_dataset, "测试集")

    print(f"格式化后 -> 训练集: {len(train_dataset)}, 验证集: {len(eval_dataset)}, 测试集: {len(test_dataset)}")

    if len(train_dataset) == 0:
        print("❌ 错误：格式化后训练集为空，请检查数据文件格式。")
        return None, None, None

    print("\n✅ 数据集准备就绪！")
    print(f"最终训练集大小: {len(train_dataset)}")
    print(f"最终验证集大小: {len(eval_dataset)}")
    print(f"最终测试集大小: {len(test_dataset)}")

    if len(train_dataset) > 0:
        print("\n--- 训练集第一条数据示例 ---")
        print(train_dataset[0])
        print("----------------------------")

    return train_dataset, eval_dataset, test_dataset


# ============================================================
# Prompt formatting
# ============================================================
def build_prompt_text(tokenizer: AutoTokenizer, prompt_messages: List[Dict[str, str]]) -> str:
    """
    Convert chat-style prompt messages into a model-readable text prompt.
    """
    try:
        return tokenizer.apply_chat_template(
            prompt_messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    except Exception:
        system_content = prompt_messages[0]["content"]
        user_content = prompt_messages[1]["content"]
        return f"{system_content}\n\n用户：{user_content}\n助手："


def remove_prompt_from_response(full_text: str, prompt_text: str) -> str:
    """
    Keep only the generated completion part if possible.
    """
    if full_text.startswith(prompt_text):
        return full_text[len(prompt_text):].strip()

    if prompt_text in full_text:
        return full_text.replace(prompt_text, "").strip()

    return full_text.strip()


# ============================================================
# Reward function utilities
# ============================================================
def standardize_herb_name(name: str) -> str:
    """
    Simplify herb name by removing common prefixes.
    """
    if not isinstance(name, str):
        return ""
    return re.sub(r"^(生|炒|炙|北|南|制|酒|蜜|鲜)", "", name.strip())


def normalize_unit(unit: str) -> str:
    unit_map = {
        "克": "g",
        "g": "g",
        "毫升": "ml",
        "ml": "ml",
        "粒": "粒",
        "枚": "枚",
        "片": "片",
        "钱": "钱",
        "付": "付",
        "滴": "滴",
        "袋": "袋",
        "匙": "匙",
        "贴": "贴",
    }
    return unit_map.get(unit.strip(), unit.strip())


def extract_prescription_items(text: str) -> List[tuple]:
    """
    Extract prescription items as (herb_name, dosage).
    Example:
        麻黄9g，大枣5枚 -> [("麻黄", "9g"), ("大枣", "5枚")]
    """
    if not isinstance(text, str):
        return []

    pattern = r"([一-龥]{2,5})\s*(\d+(?:\.\d+)?)(\s*(g|克|ml|毫升|片|粒|枚|钱|付|袋|滴|匙|贴)?)"
    matches = re.findall(pattern, text)

    items = [
        (standardize_herb_name(m[0]), f"{m[1]}{normalize_unit(m[3])}".strip())
        for m in matches
    ]
    return items


def calculate_prescription_reward(pred: str, ref: str) -> float:
    """
    Prescription reward based on herb-name overlap.
    Dosage is extracted but this reward mainly evaluates herb coverage.
    """
    try:
        pred_items = set(extract_prescription_items(pred))
        ref_items = set(extract_prescription_items(ref))

        pred_herbs = {h for h, _ in pred_items if h}
        ref_herbs = {h for h, _ in ref_items if h}

        if len(ref_herbs) == 0:
            return 0.0

        match = len(pred_herbs & ref_herbs)
        return match / len(ref_herbs)

    except Exception as e:
        print("prescription reward error:", e)
        return 0.0


def calculate_tag_reward(text: str) -> float:
    """
    Reward completeness and order of <reasoning> and <answer> tags.
    """
    if not isinstance(text, str):
        return 0.0

    reasoning_open = "<reasoning>" in text
    reasoning_close = "</reasoning>" in text
    answer_open = "<answer>" in text
    answer_close = "</answer>" in text
    reasoning_before_answer = (
        text.find("<reasoning>") < text.find("<answer>")
        if reasoning_open and answer_open
        else False
    )

    score = 0.0
    if reasoning_open:
        score += 0.2
    if reasoning_close:
        score += 0.2
    if answer_open:
        score += 0.2
    if answer_close:
        score += 0.2
    if reasoning_before_answer:
        score += 0.2

    return score


def combined_reward_func(
    completions: List[str],
    answers: List[str],
    sim_model: CrossEncoder,
    ppl_calculator: PerplexityCalculator,
    verbose: bool = False,
) -> List[float]:
    """
    Combined multi-dimensional reward function for PPO.
    Reward components:
        1. prescription reward
        2. semantic reward
        3. perplexity reward
        4. tag format reward
    """
    texts = []
    for completion in completions:
        if completion is None:
            texts.append("")
        else:
            texts.append(str(completion))

    pres_scores = [
        calculate_prescription_reward(pred, ref)
        for pred, ref in zip(texts, answers)
    ]

    try:
        sim_scores = sim_model.predict(list(zip(texts, answers)), show_progress_bar=False)
        sim_scores = [(float(s) + 1.0) / 2.0 for s in sim_scores]
    except Exception as e:
        print("semantic reward error:", e)
        traceback.print_exc()
        sim_scores = [0.0 for _ in texts]

    try:
        ppl_values = ppl_calculator.calculate(texts)
        ppl_scores = [
            1.0 / (1.0 + math.log(float(pv) + 1.0))
            for pv in ppl_values
        ]
    except Exception as e:
        print("ppl reward error:", e)
        traceback.print_exc()
        ppl_scores = [0.0 for _ in texts]

    tag_scores = [
        calculate_tag_reward(txt)
        for txt in texts
    ]

    raw_scores = {
        "prescription": torch.tensor(pres_scores, dtype=torch.float32),
        "semantic": torch.tensor(sim_scores, dtype=torch.float32),
        "ppl": torch.tensor(ppl_scores, dtype=torch.float32),
        "tag": torch.tensor(tag_scores, dtype=torch.float32),
    }

    # For PPO batch size = 1, standardization will produce unstable values.
    # Therefore, we use direct weighted sum here.
    combined = (
        WEIGHTS["prescription"] * raw_scores["prescription"]
        + WEIGHTS["semantic"] * raw_scores["semantic"]
        + WEIGHTS["ppl"] * raw_scores["ppl"]
        + WEIGHTS["tag"] * raw_scores["tag"]
    )

    if verbose:
        print("pres_scores:", pres_scores)
        print("sim_scores:", sim_scores)
        print("ppl_scores:", ppl_scores)
        print("tag_scores:", tag_scores)
        print("combined scores:", combined.tolist())

    return combined.tolist()


# ============================================================
# Optional PPO patch
# ============================================================
def apply_unsloth_patch():
    """
    Apply Unsloth FastRL patch for PPO if supported.
    """
    if PatchFastRL is None:
        print("Unsloth is not available. Continue without Unsloth patch.")
        return

    try:
        print("🦥 Unsloth: applying FastRL patch for PPO experiment.")
        PatchFastRL("PPO", None)
    except Exception as e:
        print(f"Warning: Unsloth PPO patch failed or is not supported: {e}")
        print("Continue PPO training without Unsloth patch.")


# ============================================================
# PPO model loading
# ============================================================
def load_ppo_model_and_tokenizer(
    model_source_path: str = BASE_MODEL_PATH,
) -> Tuple[AutoModelForCausalLMWithValueHead, Any, AutoTokenizer]:
    """
    Load Qwen2.5-14B-Instruct with a value head for PPO training.
    PPO requires a value function, so AutoModelForCausalLMWithValueHead is used.
    """
    print(f"Loading PPO model with value head from: {model_source_path}")

    tokenizer = AutoTokenizer.from_pretrained(
        model_source_path,
        local_files_only=True,
        trust_remote_code=True,
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    tokenizer.padding_side = "left"

    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32

    model = AutoModelForCausalLMWithValueHead.from_pretrained(
        model_source_path,
        torch_dtype=dtype,
        device_map="auto",
        trust_remote_code=True,
        local_files_only=True,
    )

    ref_model = create_reference_model(model)

    print("PPO policy model and reference model loaded successfully.")

    return model, ref_model, tokenizer


# ============================================================
# PPO trainer configuration
# ============================================================
def configure_ppo_training(model, ref_model, tokenizer):
    """
    Configure PPO trainer for the comparative ablation experiment.
    """
    ppo_config = PPOConfig(
        learning_rate=5e-6,
        batch_size=1,
        mini_batch_size=1,
        gradient_accumulation_steps=2,
        optimize_cuda_cache=True,
        target_kl=0.1,
        ppo_epochs=4,
        seed=3407,
        log_with=None,
    )

    try:
        ppo_trainer = PPOTrainer(
            config=ppo_config,
            model=model,
            ref_model=ref_model,
            tokenizer=tokenizer,
        )
    except TypeError:
        # Some TRL versions use processing_class instead of tokenizer.
        ppo_trainer = PPOTrainer(
            args=ppo_config,
            model=model,
            ref_model=ref_model,
            processing_class=tokenizer,
        )

    return ppo_trainer


# ============================================================
# PPO training loop
# ============================================================
def train_with_ppo(
    ppo_trainer,
    tokenizer: AutoTokenizer,
    train_dataset: Dataset,
    sim_model: CrossEncoder,
    ppl_calculator: PerplexityCalculator,
    output_dir: str = OUTPUT_DIR,
    max_steps: int = 1000,
):
    """
    PPO training loop:
        1. Build prompt.
        2. Generate response.
        3. Compute reward.
        4. Run PPO update.
    """
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    generation_kwargs = {
        "max_new_tokens": 512,
        "do_sample": True,
        "top_p": 0.9,
        "temperature": 0.7,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }

    print("\n--- Starting PPO Training ---")
    print(f"Total PPO steps: {max_steps}")
    print("Base model:", BASE_MODEL_PATH)
    print("Reward function: same multi-dimensional reward function as GRPO")
    print("Reward weights:", WEIGHTS)
    print("Output directory:", output_dir)

    device = ppo_trainer.accelerator.device if hasattr(ppo_trainer, "accelerator") else torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for step, example in enumerate(train_dataset):
        if step >= max_steps:
            break

        prompt_messages = example["prompt"]
        answer = example["answer"]

        prompt_text = build_prompt_text(tokenizer, prompt_messages)

        query_tensor = tokenizer(
            prompt_text,
            return_tensors="pt",
            truncation=True,
            max_length=512,
        )["input_ids"].squeeze(0).to(device)

        try:
            response_tensor = ppo_trainer.generate(
                query_tensor,
                **generation_kwargs,
            )
        except TypeError:
            response_tensor = ppo_trainer.generate(
                [query_tensor],
                **generation_kwargs,
            )[0]

        if response_tensor.dim() > 1:
            response_tensor_for_decode = response_tensor.squeeze(0)
        else:
            response_tensor_for_decode = response_tensor

        full_response_text = tokenizer.decode(
            response_tensor_for_decode,
            skip_special_tokens=True,
        )

        completion_text = remove_prompt_from_response(full_response_text, prompt_text)

        rewards = combined_reward_func(
            completions=[completion_text],
            answers=[answer],
            sim_model=sim_model,
            ppl_calculator=ppl_calculator,
            verbose=(step % 50 == 0),
        )

        reward_tensor = torch.tensor(rewards[0], dtype=torch.float32).to(device)

        try:
            stats = ppo_trainer.step(
                [query_tensor],
                [response_tensor_for_decode],
                [reward_tensor],
            )
        except Exception as e:
            print(f"❌ PPO step failed at step {step}: {e}")
            traceback.print_exc()
            continue

        if step % 10 == 0:
            ppo_loss = stats.get("ppo/loss/total", stats.get("loss/total", 0.0)) if isinstance(stats, dict) else 0.0
            kl_value = stats.get("objective/kl", stats.get("kl", 0.0)) if isinstance(stats, dict) else 0.0

            print(
                f"Step {step:04d} | "
                f"reward: {rewards[0]:.4f} | "
                f"ppo_loss: {float(ppo_loss):.4f} | "
                f"kl: {float(kl_value):.4f}"
            )

            print("Generated sample:")
            print(completion_text[:500].replace("\n", "\\n"))
            print("-" * 80)

        if step > 0 and step % 100 == 0:
            ckpt_dir = os.path.join(output_dir, f"checkpoint-{step}")
            os.makedirs(ckpt_dir, exist_ok=True)
            print(f"Saving checkpoint to: {ckpt_dir}")
            ppo_trainer.model.save_pretrained(ckpt_dir)
            tokenizer.save_pretrained(ckpt_dir)

    print("\n✅ PPO training finished successfully!")
    print(f"Saving final PPO model to: {output_dir}")

    os.makedirs(output_dir, exist_ok=True)
    ppo_trainer.model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)


# ============================================================
# Main
# ============================================================
def main():
    if torch.cuda.is_available():
        device = "cuda"
        print("CUDA available. Using GPU.")
        try:
            print(f"GPU Name: {torch.cuda.get_device_name(0)}")
        except Exception as e:
            print(f"Could not get GPU name: {e}")
    else:
        device = "cpu"
        print("CUDA not available. Using CPU. PPO training will be very slow.")

    # Optional PPO patch
    apply_unsloth_patch()

    # Load PPO model, reference model, and tokenizer
    try:
        model, ref_model, tokenizer = load_ppo_model_and_tokenizer()
        print("PPO model, reference model, and tokenizer loaded successfully.")
    except Exception as e:
        print(f"❌ Fatal Error during PPO model loading: {e}")
        traceback.print_exc()
        return

    # Load dataset
    try:
        train_dataset, eval_dataset, test_dataset = get_medical_dataset(DATASET_PATH)
    except Exception as e:
        print(f"❌ Fatal Error during dataset loading: {e}")
        traceback.print_exc()
        return

    if train_dataset is None or len(train_dataset) == 0:
        print("Dataset loading failed or resulted in an empty training dataset. Exiting.")
        return

    # Load reward models
    try:
        print(f"Loading semantic CrossEncoder model from: {CROSS_ENCODER_PATH}")
        sim_model = CrossEncoder(CROSS_ENCODER_PATH, device=device)
        print("Semantic CrossEncoder model loaded.")

        ppl_calculator = PerplexityCalculator(
            model_name=PERPLEXITY_MODEL_PATH,
            device=device,
        )
        print("Perplexity calculator initialized.")
    except Exception as e:
        print(f"❌ Fatal Error initializing reward models: {e}")
        traceback.print_exc()
        return

    # Configure PPO trainer
    try:
        ppo_trainer = configure_ppo_training(
            model=model,
            ref_model=ref_model,
            tokenizer=tokenizer,
        )
        print("PPO trainer configured successfully.")
    except Exception as e:
        print(f"❌ Fatal Error configuring PPO Trainer: {e}")
        traceback.print_exc()
        return

    # PPO training
    try:
        train_with_ppo(
            ppo_trainer=ppo_trainer,
            tokenizer=tokenizer,
            train_dataset=train_dataset,
            sim_model=sim_model,
            ppl_calculator=ppl_calculator,
            output_dir=OUTPUT_DIR,
            max_steps=1000,
        )
    except Exception as e:
        if "CUDA out of memory" in str(e):
            print(f"\n❌ PPO training failed: CUDA out of memory: {e}")
            print("Please reduce max_new_tokens, batch_size, or use a GPU with larger memory.")
        else:
            print(f"\n❌ PPO training failed: {e}")
        traceback.print_exc()


if __name__ == "__main__":
    main()
