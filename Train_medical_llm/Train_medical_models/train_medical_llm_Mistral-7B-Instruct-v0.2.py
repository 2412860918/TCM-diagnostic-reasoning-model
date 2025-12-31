
import torch
from trl.trainer.utils import selective_log_softmax as _orig_sls
import trl.trainer.utils as _u

def patched_sls(logits: torch.Tensor, input_ids_batch: torch.Tensor):
    """
    1) 如果 logits.seq_len 是 input_ids.seq_len 的整数倍（>=2），
       就拆成多份算，再均值。
    2) 否则，不论多长或多短，都先截/补齐到 input_ids.seq_len，
       再交给原版 _orig_sls 计算。
    """
    batch, seq_logits, vocab = logits.size()
    seq_input = input_ids_batch.size(1)

    # 整数倍拆分
    if seq_logits % seq_input == 0 and (seq_logits // seq_input) >= 2:
        n = seq_logits // seq_input
        parts = torch.chunk(logits, n, dim=1)
        per_tok = [ _orig_sls(p, input_ids_batch) for p in parts ]
        return torch.stack(per_tok, dim=0).mean(dim=0)

    # 其他情况：截/补齐
    if seq_logits >= seq_input:
        logits_cut = logits[:, :seq_input, :]
    else:
        pad_len = seq_input - seq_logits
        pad = torch.zeros(batch, pad_len, vocab, device=logits.device, dtype=logits.dtype)
        logits_cut = torch.cat([logits, pad], dim=1)

    return _orig_sls(logits_cut, input_ids_batch)

# 应用 Monkey‑patch （仅在当前脚本里生效，不改源码文件）
_u.selective_log_softmax = patched_sls
# =======================================================================

import os
import torch
import re
import requests
from datasets import load_dataset, Dataset
from sklearn.model_selection import train_test_split
from typing import List, Tuple, Dict, Any
from transformers import AutoModelForCausalLM, AutoTokenizer
from sentence_transformers import CrossEncoder
from trl import GRPOConfig, GRPOTrainer
from unsloth import FastLanguageModel, PatchFastRL, is_bfloat16_supported
# from huggingface_hub import notebook_login # Not needed for offline local training
import traceback
import math
class PerplexityCalculator:
    def __init__(self, model_name="gpt2-chinese-cluecorpussmall", device="cuda"):
        """
        Initializes the perplexity calculator using a local model.
        Recommended Qwen/Qwen1.5-0.5B-Chat for its quality and lightweight nature.
        """
        local_perplexity_model_path = "gpt2-chinese-cluecorpussmall"
        # --------------------------------------------------------------------------------

        print(f"正在加载困惑度计算模型: {local_perplexity_model_path}...")

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(local_perplexity_model_path, local_files_only=True)
        except Exception as e:
            print(f"❌ Error loading perplexity model Tokenizer from '{local_perplexity_model_path}': {e}")
            print(f"Please ensure the local path '{local_perplexity_model_path}' exists IN THE CONTAINER")
            print("and contains tokenizer files (e.g., tokenizer.json, tokenizer_config.json, vocab.json, merges.txt).")
            traceback.print_exc() # Print traceback for tokenizer loading error
            raise # Re-raise the exception to stop execution if tokenizer loading fails

        self.device = device

        # Ensure tokenizer.pad_token is set for batch processing
        if self.tokenizer.pad_token is None:
            if self.tokenizer.eos_token:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            else:
                # If no eos_token either, add a default pad token. This might require resizing embeddings later.
                # Adding a special token will increase the tokenizer size by 1.
                self.tokenizer.add_special_tokens({'pad_token': '<|pad|>'})
                # The pad_token property should now be set to the added token
                # print(f"Warning: Perplexity model tokenizer did not have pad_token or eos_token. Added and set to '{self.tokenizer.pad_token}'")


        try:
            # Load model from local path. HF_HUB_OFFLINE=1 forces local loading.
            # Removed local_files_only=True based on previous errors.
            self.model = AutoModelForCausalLM.from_pretrained(local_perplexity_model_path, local_files_only=True).to(self.device)
        except Exception as e:
            print(f"❌ Error loading perplexity model from '{local_perplexity_model_path}': {e}")
            print(f"Please ensure the local path '{local_perplexity_model_path}' exists IN THE CONTAINER")
            print("and contains model files (e.g., *.safetensors, pytorch_model.bin, config.json).")
            traceback.print_exc() # Print traceback for model loading error
            raise # Re-raise the exception

        # Resize token embeddings if a new pad_token was added and model vocabulary size is smaller
        # This check needs to be done AFTER loading the model
        if len(self.tokenizer) > self.model.get_input_embeddings().weight.shape[0]:
             print(f"Resizing perplexity model embeddings from {self.model.get_input_embeddings().weight.shape[0]} to {len(self.tokenizer)} to match tokenizer size...")
             try:
                  self.model.resize_token_embeddings(len(self.tokenizer))
                  print("Embeddings resized.")
             except Exception as e:
                  print(f"警告：无法调整困惑度模型的词嵌入大小：{e}. 这可能导致使用新 pad_token 时出现问题。")
                  traceback.print_exc() # Print traceback for resize error


        self.model.eval() # Set model to evaluation mode
        print("困惑度模型加载完成。")

    def calculate(self, texts: List[str], batch_size=8) -> List[float]:
        """Calculate perplexity for a list of texts. Lower is better."""
        perplexities_with_indices = [] # Store (original_index, perplexity) tuples
        device = self.device # Use the device set during initialization

        for i in range(0, len(texts), batch_size):
            # Get the current batch slice
            batch_slice = texts[i:i+batch_size]

            # Filter out empty strings, None values, and whitespace-only strings from the current batch slice
            valid_batch = [t for t in batch_slice if t is not None and t.strip()]

            # Store original indices for valid items in the current slice relative to the full 'texts' list
            original_indices_in_full_list = [i + j for j, t in enumerate(batch_slice) if t is not None and t.strip()]

            if not valid_batch:
                # If the entire batch slice is empty or invalid, assign high perplexity to all items in slice
                for j in range(len(batch_slice)):
                     perplexities_with_indices.append((i + j, 10000.0)) # Append original index + i
                continue # Skip to the next batch

            try:
                # Determine max truncation length based on model limits and a hard limit (200)
                max_model_length = getattr(self.model.config, "max_position_embeddings", 512)
                truncation_max_length = min(200, max_model_length) # Use the smaller of the hard limit (200) and the model's max length

                # Tokenize the valid batch
                encodings = self.tokenizer(
                    valid_batch, # Use the filtered valid batch
                    return_tensors="pt", # Return PyTorch tensors
                    padding=True, # Pad the batch to the longest sequence
                    truncation=True, # Truncate if longer than max_length
                    max_length=truncation_max_length
                ).to(device) # Move encodings to the correct device

                # Ensure input_ids and attention_mask are on the correct device (should be already after .to(device))
                input_ids = encodings.input_ids
                attention_mask = encodings.attention_mask

                # Calculate loss in no_grad context for efficiency
                with torch.no_grad():
                    # Provide labels for loss calculation (language modeling objective)
                    outputs = self.model(input_ids, attention_mask=attention_mask, labels=input_ids)

                loss = outputs.loss
                # Check for problematic loss values (NaN, Inf, or excessively large values indicating a problem)
                if torch.isnan(loss) or torch.isinf(loss) or (loss.item() > 1000 and loss.item() != float('inf')):
                     print(f"警告：困惑度计算中出现 NaN/Inf Loss 或 Loss 过大 ({loss.item():.2f})，为该批次有效样本赋予高困惑度。")
                     batch_perplexity = 10000.0 # Assign a high perplexity in case of issues
                else:
                     batch_perplexity = torch.exp(loss).item() # Calculate perplexity from loss (exp(loss))

                # Map the calculated perplexity score back to the original indices in the full 'texts' list
                # Since perplexity is calculated per batch, the same score is assigned to all items in the valid batch
                for original_idx in original_indices_in_full_list:
                    perplexities_with_indices.append((original_idx, batch_perplexity))


            except Exception as e:
                print(f"计算困惑度时发生错误: {str(e)}")
                # If batch calculation fails due to any exception, assign a high perplexity to all valid items in the slice
                for original_idx in original_indices_in_full_list:
                     perplexities_with_indices.append((original_idx, 10000.0))
                traceback.print_exc() # Print traceback for calculation error


        # Reconstruct the final list of perplexities for ALL input texts, maintaining original order
        # Initialize with the high penalty value (10000.0) for items that were not processed
        final_perplexities = [10000.0] * len(texts)
        # Fill in the calculated perplexities for items that were successfully processed
        for original_idx, p in perplexities_with_indices:
             # Safety check to ensure the index is within the bounds of the original texts list
             if 0 <= original_idx < len(final_perplexities):
                 final_perplexities[original_idx] = p

        # The list final_perplexities is now in the same order as the input 'texts' list
        # Each element corresponds to the perplexity of the text at the same index in 'texts'.
        # 10000.0 indicates an empty string, an error during calculation, or a skipped batch.
        return final_perplexities
# !!! IMPORTANT: Force Hugging Face Hub into offline mode !!!
# This ensures that the library will ONLY look for local files
# and will not attempt any network requests to validate paths as Hub IDs.
os.environ["HF_HUB_OFFLINE"] = "1"
print("Hugging Face Hub offline mode is ENABLED.")
# -------------------------------------------------------
ppl_calculator = PerplexityCalculator(
    model_name="gpt2-chinese-cluecorpussmall", device="cuda"
)
sim_model = CrossEncoder(
    "BAAIbge-reranker-large", device="cuda"
)

# --- Patch and Environment Setup ---
def apply_unsloth_patch():
    """Apply Unsloth patches for faster RL training."""
    print("🦥 Unsloth: Will patch your computer to enable 2x faster free finetuning.")
    print("🦥 Unsloth Zoo will now patch everything to make training faster!")
    PatchFastRL("GRPO", FastLanguageModel)
    # Optional: Remove these info logs if they are cluttering the output
    # print("INFO 07-07 03:42:57 [importing.py:53] Triton module has been replaced with a placeholder.")
    # print("INFO 07-07 03:42:57 [__init__.py:239] Automatically detected platform cuda.")


# --- Model Loading ---
def load_model_and_tokenizer(max_seq_length=1024, lora_rank=64):
    """Load Qwen2.5 3B Instruct model and Tokenizer from local path, apply LoRA."""
    model_source_path = "/app/Mistral-7B-Instruct-v0.2"
    # --------------------------------------------------------------------------

    print(f"Loading Qwen 2.5 3B Instruct model and tokenizer from: {model_source_path}")
    try:
        # With HF_HUB_OFFLINE=1, from_pretrained should prioritize local loading.
        # Remove local_files_only=True as it might cause unexpected validation in some versions.
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=model_source_path,  # <--- Use the local model path
            max_seq_length=max_seq_length,
            load_in_4bit=True, # Load in 4bit for memory efficiency
            # fast_inference=True, # Note: fast_inference=True enables vLLM for inference after training.
                               # Keep this if vLLM is installed and you plan to use it for inference.
                               # Set to False or remove if not using vLLM inference.
            max_lora_rank=lora_rank, # LoRA rank
            gpu_memory_utilization=0.5 # Adjust if OutOfMemoryError occurs (Fraction of total GPU memory)
            # local_files_only=True # Removed, rely on HF_HUB_OFFLINE=1
        )
        
        print("Base model and tokenizer loaded.")
    except Exception as e:
        print(f"❌ Error loading base model from '{model_source_path}': {e}")
        print(f"Please ensure the local path '{model_source_path}' exists IN THE CONTAINER")
        print("and contains all necessary model files (config.json, model weights, tokenizer files).")
        print("Also check installed versions of transformers and huggingface_hub.")
        traceback.print_exc()
        raise # Re-raise the exception to stop execution if base model loading fails

    print("Applying PEFT / LoRA adapter...")
    # Apply PEFT / LoRA adapter to the base model
    model = FastLanguageModel.get_peft_model(
        model,
        r=lora_rank, # LoRA rank
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ], # Standard target modules for attention and feed-forward layers
        lora_alpha=lora_rank, # LoRA alpha (scaling factor)
        use_gradient_checkpointing="unsloth", # Enable memory optimization for long contexts
        random_state=3407, # For reproducibility
    )
    print("Model and Tokenizer loaded and PEFT applied.")
    return model, tokenizer

# --- Data Preparation ---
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

def get_medical_dataset(file_path: str) -> Tuple[Dataset, Dataset, Dataset] | Tuple[None, None, None]:
    """
    Load, format, and split the Chinese medical data from a local JSON file.
    Adapts to your data.json file format.
    Args:
        file_path (str): Path to your local data.json file inside the container.
    Returns:
        Tuple[Dataset, Dataset, Dataset]: Tuple containing train, validation, and test datasets, or (None, None, None) on failure.
    """
    print(f"正在从 '{file_path}' 加载数据...")

    try:
        # load_dataset can load from local json file directly
        # Because HF_HUB_OFFLINE is set, it won't try to download anything related to dataset scripts.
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

    # Convert to pandas DataFrame for train_test_split, then back to Dataset
    df = raw_dataset.to_pandas()

    print("正在划分为训练集(80%)、验证集(10%)和测试集(10%)...")

    # Ensure enough data for split
    if len(df) < 10: # Requires at least 10 samples for 80/10/10 split
        print("警告：数据量太少，无法进行有效的划分 (需要至少10条)。将使用所有数据作为训练集，并复制作为验证集和测试集。不推荐用于实际评估。")
        train_df = df
        eval_df = df.copy() # Use copy to avoid modifying original df
        test_df = df.copy() # Use copy to avoid modifying original df
    else:
        # Perform the train/validation/test split
        train_df, temp_df = train_test_split(df, test_size=0.2, random_state=42)
        eval_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=42)


    print(f"划分完成 -> 训练集: {len(train_df)}, 验证集: {len(eval_df)}, 测试集: {len(test_df)}")

    # Convert back to Hugging Face Dataset
    train_dataset = Dataset.from_pandas(train_df)
    eval_dataset = Dataset.from_pandas(eval_df)
    test_dataset = Dataset.from_pandas(test_df)

    def map_fn(example):
        # Ensure 'Question' and 'Response' columns exist in the raw data
        # Using .get() with None allows graceful handling of missing keys
        question = example.get('Question', None)
        response = example.get('Response', None)
        # Filter out samples missing essential fields
        if question is None or response is None:
             print(f"警告：数据中缺少 'Question' 或 'Response' 字段，跳过该样本: {example}")
             return None # Return None to easily filter out invalid data

        return {
            'prompt': [
                {'role': 'system', 'content': SYSTEM_PROMPT},
                {'role': 'user', 'content': question}
            ],
            'answer': response, # 'answer' field is used for reward function comparison
            'question': question # Keep original question for potential debugging
        }

    # Identify columns to remove (original columns and pandas index columns)
    # Filter column names to remove based on actual columns in the dataset
    cols_to_remove_candidates = ['Question', 'Complex_CoT', 'Response', '__index_level_0__', 'index']
    cols_to_remove_train = [col for col in cols_to_remove_candidates if col in train_dataset.column_names]
    cols_to_remove_eval = [col for col in cols_to_remove_candidates if col in eval_dataset.column_names]
    cols_to_remove_test = [col for col in cols_to_remove_candidates if col in test_dataset.column_names]


    print("格式化训练集...")
    # Apply the map function and filter out None results (invalid samples)
    train_dataset = train_dataset.map(map_fn, remove_columns=cols_to_remove_train).filter(lambda x: x is not None)
    print("格式化验证集...")
    eval_dataset = eval_dataset.map(map_fn, remove_columns=cols_to_remove_eval).filter(lambda x: x is not None)
    print("格式化测试集...")
    test_dataset = test_dataset.map(map_fn, remove_columns=cols_to_remove_test).filter(lambda x: x is not None)


    # Final check of dataset sizes after filtering
    print(f"格式化后 -> 训练集: {len(train_dataset)}, 验证集: {len(eval_dataset)}, 测试集: {len(test_dataset)}")

    # Check if training dataset is empty after processing
    if len(train_dataset) == 0:
        print("❌ 错误：格式化后训练集为空，请检查数据文件格式和 map_fn 函数的逻辑！")
        return None, None, None # Return None to indicate data loading failure


    print("\n✅ 数据集准备就绪！")
    print(f"最终训练集大小: {len(train_dataset)}")
    print(f"最终验证集大小: {len(eval_dataset)}")
    print(f"最终测试集大小: {len(test_dataset)}")
    # Print a sample from the training set if it's not empty
    if len(train_dataset) > 0:
        print("\n--- 训练集第一条数据示例 ---")
        print(train_dataset[0])
        print("----------------------------")

    return train_dataset, eval_dataset, test_dataset

# --- Reward Functions ---



def semantic_correctness(responses: List[str], answers: List[str]) -> List[float]:
    """Calculate semantic similarity using a local Cross-Encoder model. Higher is better."""
    print("Calculating semantic correctness...")

    local_cross_encoder_path = "BAAIbge-reranker-large"  
    

    print(f"Loading CrossEncoder model from: {local_cross_encoder_path}")
    try:
        
        model = CrossEncoder(local_cross_encoder_path, device="cuda")
    except Exception as e:
        print(f"❌ Error loading CrossEncoder model from '{local_cross_encoder_path}': {e}")
        print(f"Please ensure the local path '{local_cross_encoder_path}' exists IN THE CONTAINER")
        print("and contains Cross-Encoder model files (e.g., pytorch_model.bin, config.json, tokenizer files).")
        traceback.print_exc()
        raise 

    with torch.no_grad(): 
        
        inputs = list(zip(responses, answers)) 

        
        similarities = model.predict(inputs, show_progress_bar=False).tolist()

        
        similarities = [-1.0 if response == "" else similarity for response, similarity in zip(responses, similarities)]
    return similarities 
def normalize_dosage_string(dosage_str: str) -> str:
    """
    Standardize dosage string by removing remarks in parentheses and unifying units.
    Example: "10g(先煎)" -> "10g", "10克" -> "10g", "6枚" -> "6枚", "3片" -> "3片"
    """
    if not isinstance(dosage_str, str):
        return str(dosage_str)

    cleaned_str = re.sub(r'\s*\(.*?\)', '', dosage_str).strip()
    cleaned_str = cleaned_str.lower()
    if '克' in cleaned_str:
        cleaned_str = cleaned_str.replace('克', 'g')
    return cleaned_str


def extract_prescription_items(text: str) -> Dict[str, str]:
    """
    Extracts medicinal ingredients and their dosages from a given text.
    1. Prioritizes finding a "处方" (prescription) block.
    2. Splits the block into individual ingredient entries.
    3. Parses each entry for ingredient name and standardized dosage, handling "各" (each) usage.
    Returns a dictionary where keys are ingredient names and values are standardized dosage strings.
    """
    prescription_dict = {}
    
    prescription_block_match = re.search(r'处方\s*\n([\s\S]*?)(?=\n\n|\Z)', text, re.DOTALL)
    
    prescription_text = ""
    if prescription_block_match:
        prescription_text = prescription_block_match.group(1).strip()
    
    if not prescription_text:
        return prescription_dict

    raw_items = [item.strip() for item in re.split(r'[，、；\s\n]+', prescription_text) if item.strip()]

    for item_str in raw_items:
        # Handle "各" (each) usage (e.g., "生熟地各15g", "赤白芍各10g")
        if "各" in item_str and re.search(r'[\u4e00-\u9fa5\s]+各\s*\d', item_str):
            parts = item_str.split('各')
            if len(parts) == 2:
                drug_names_part = parts[0].strip()
                dosage_raw_with_remarks = parts[1].strip()
                
                dosage_match = re.search(r'(\d+\.?\d*[\s]*[g枚克片]?)', dosage_raw_with_remarks, re.IGNORECASE)
                if not dosage_match:
                    dosage_match = re.search(r'(\d+\.?\d*)', dosage_raw_with_remarks)

                if dosage_match:
                    standardized_dosage = normalize_dosage_string(dosage_match.group(0))
                    
                    if "生熟地" in drug_names_part:
                        prescription_dict["生地"] = standardized_dosage
                        prescription_dict["熟地"] = standardized_dosage
                    elif "赤白芍" in drug_names_part:
                        prescription_dict["赤芍"] = standardized_dosage
                        prescription_dict["白芍"] = standardized_dosage
                    else:
                        sub_drugs = [d.strip() for d in re.split(r'[、\s,]', drug_names_part) if d.strip()]
                        for sd in sub_drugs:
                            if sd and not re.fullmatch(r'\d+\.?\d*[\s]*[g枚克片]?', sd, re.IGNORECASE):
                                prescription_dict[sd] = standardized_dosage
                continue

        # Standard "IngredientName Dosage" pattern
        match = re.search(r'(.+?)\s*(\d+\.?\d*[\s]*[g枚克片]?)(.*)$', item_str, re.IGNORECASE)
        
        if match:
            drug_name_raw = match.group(1).strip()
            dosage_value_raw = match.group(2).strip()
            trailing_remarks = match.group(3).strip()
            
            drug_name_clean = re.sub(r'(\d+\.?\d*[\s]*[g枚克片]?|\(.*\))', '', drug_name_raw, flags=re.IGNORECASE).strip()
            
            full_dosage_string_to_normalize = f"{dosage_value_raw} {trailing_remarks}".strip()
            standardized_dosage = normalize_dosage_string(full_dosage_string_to_normalize)
            
            if drug_name_clean and not re.fullmatch(r'\d+\.?\d*[\s]*[g枚克片]?', drug_name_clean, re.IGNORECASE):
                prescription_dict[drug_name_clean] = standardized_dosage

    return prescription_dict


def prescription_adherence_reward(generated_texts: List[str], ground_truth_answers: List[str]) -> List[float]:
    """
    Reward function: Evaluates the adherence of generated prescriptions to reference prescriptions.
    Focuses on matching ingredient names and dosages.
    Reward scale: 0.0 - 1.0 (with partial scores for ingredient match, penalties for hallucination)
    """
    rewards = []

    for i in range(len(generated_texts)):
        generated_content = generated_texts[i]
        ground_truth_answer = ground_truth_answers[i]

        gt_drugs = extract_prescription_items(ground_truth_answer)
        gen_drugs = extract_prescription_items(generated_content)

        score = 0.0
        
        # If ground truth has no parsable drugs, skip or penalize as per strategy.
        # Here, if GT has no drugs but model generated some -> penalize. Else, neutral.
        if not gt_drugs:
            if gen_drugs:
                 rewards.append(0.0) # Penalty for generating when GT is empty for prescription
            else:
                 rewards.append(0.0) # Neutral if both are empty
            continue

        # If model generated no drugs, it gets 0 score for this component.
        if not gen_drugs:
            rewards.append(0.0)
            continue

        num_correct_ingredient_dosage = 0
        num_correct_ingredient_only = 0
        
        for gt_drug_name, gt_dosage in gt_drugs.items():
            if gt_drug_name in gen_drugs:
                if normalize_dosage_string(gen_drugs[gt_drug_name]) == normalize_dosage_string(gt_dosage):
                    num_correct_ingredient_dosage += 1
                else:
                    num_correct_ingredient_only += 0.5 # Partial credit for correct ingredient, wrong dosage

        hallucinated_drugs_count = 0
        for gen_drug_name in gen_drugs.keys():
            if gen_drug_name not in gt_drugs:
                hallucinated_drugs_count += 1

        # Base score (before penalties): Correct full matches get 1.0, partial matches get 0.5
        base_score_sum = num_correct_ingredient_dosage * 1.0 + num_correct_ingredient_only * 1.0 # num_correct_ingredient_only is already 0.5

        # Normalize the base score to a 0-1 range based on total GT drugs
        normalized_base_reward = base_score_sum / len(gt_drugs) if len(gt_drugs) > 0 else 0.0

        # Apply penalty for hallucinated drugs
        hallucination_penalty_per_item = 0.2 # Each hallucinated drug deducts 0.2 from score
        total_hallucination_penalty = hallucinated_drugs_count * hallucination_penalty_per_item
        
        # Final reward for this sample
        final_sample_reward = normalized_base_reward - total_hallucination_penalty

        # Clamp the reward between 0.0 and 1.0
        rewards.append(max(0.0, min(final_sample_reward, 1.0)))

    return rewards

def tag_presence_reward(completions: List[str]) -> List[float]:
    """
    Reward function: Evaluates the completeness, order, and non-emptiness of <reasoning> and <answer> tags.
    - 1.0: Both tags present, non-empty, and in correct order (<reasoning> before <answer>).
    - 0.5: Both tags present, non-empty, but in incorrect order.
    - 0.0: Both tags present, but at least one is empty (e.g., <reasoning></reasoning>).
    - -0.5: Exactly one required tag is missing (or is empty while the other is present/non-empty).
    - -1.0: Both tags are missing, or all found tags are effectively empty/invalid.
    """
    rewards = []
    for generated_content in completions:
        # Check if tags exist AND contain non-whitespace content
        # \s*(?!\s*</tag>): ensures content is not just whitespace. .+?: ensures at least one character.
        has_reasoning_with_content = bool(re.search(r'<reasoning>\s*(?!\s*</reasoning>).+?</reasoning>', generated_content, re.DOTALL | re.IGNORECASE))
        has_answer_with_content = bool(re.search(r'<answer>\s*(?!\s*</answer>).+?</answer>', generated_content, re.DOTALL | re.IGNORECASE))

        # Check raw tag presence and their starting indices for order
        reasoning_tag_start_idx = generated_content.lower().find("<reasoning>")
        answer_tag_start_idx = generated_content.lower().find("<answer>")

        # Determine if raw tags are present at all (regardless of content)
        has_raw_reasoning_tag = (reasoning_tag_start_idx != -1)
        has_raw_answer_tag = (answer_tag_start_idx != -1)

        # Determine if the order is correct IF both are present
        correct_order = (has_raw_reasoning_tag and has_raw_answer_tag and reasoning_tag_start_idx < answer_tag_start_idx)

        reward = 0.0 # Default starting reward for this sample

        if has_reasoning_with_content and has_answer_with_content:
            if correct_order:
                reward = 1.0 # Perfect: Both tags with content, correct order
            else:
                reward = 0.5 # Good content, but order is wrong (minor penalty)
        elif (has_raw_reasoning_tag and not has_reasoning_with_content) or \
             (has_raw_answer_tag and not has_answer_with_content):
            # One or both tags exist but are empty (e.g., <tag></tag> or <tag>   </tag>)
            reward = 0.0 # Significant penalty for empty tags
        elif (has_raw_reasoning_tag and not has_raw_answer_tag) or \
             (not has_raw_reasoning_tag and has_raw_answer_tag):
            # Exactly one of the required tags is completely missing from the output
            reward = -0.5 # Strong penalty for missing a whole section
        else:
            # Neither tag is found, or both are invalid/empty (handled by previous conditions)
            reward = -1.0 # Severest penalty: Completely unformatted or empty

        rewards.append(reward)
    
    return rewards










WEIGHTS = {
    'prescription': 0.4,
    'semantic':    0.3,
    'ppl':         0.2,
    'tag':         0.1,
}

def standardize_herb_name(name: str) -> str:
    """
    简化药名：去掉“生”“炒”“炙”“北”“南”等前缀
    """
    return re.sub(r'^(生|炒|炙|北|南|制|酒|蜜|鲜)', '', name)

def normalize_unit(unit: str) -> str:
    unit_map = {
        '克': 'g', 'g': 'g', '毫升': 'ml', 'ml': 'ml',
        '粒': '粒', '枚': '枚', '片': '片',
        '钱': '钱', '付': '付', '滴': '滴', '袋': '袋', '匙': '匙', '贴': '贴'
    }
    return unit_map.get(unit.strip(), unit.strip())

def extract_prescription_items(text: str) -> List[tuple]:
    """
    提取中医处方中的 (药名, 剂量字符串)，标准化药名与单位。
    返回一个列表：如 [("麻黄", "9g"), ("大枣", "5枚")]
    """
    pattern = r'([一-龥]{2,5})\s*(\d+(?:\.\d+)?)(\s*(g|克|ml|毫升|片|粒|枚|钱|付|袋|滴|匙|贴)?)'
    matches = re.findall(pattern, text)
    items = [
        (standardize_herb_name(m[0]), f"{m[1]}{normalize_unit(m[3])}".strip())
        for m in matches
    ]
    return items

def combined_reward_func(
    prompts: List[List[Dict[str, str]]],
    completions: List[List[Dict[str, str]]],
    answers:   List[str] = None,
    answer:    List[str] = None,
    **kwargs
) -> List[float]:
    if answers is None:
        answers = answer

    print("--- Enter combined_reward_func ---")
    print("prompts[0]:", prompts[0])
    print("completion sample:", completions[0])
    print("answer sample:", answers[0])

    texts = []
    for c in completions:
        if isinstance(c, list) and isinstance(c[0], dict):
            texts.append(c[0].get('content', ''))
        elif isinstance(c, dict):
            texts.append(c.get('generated_text', ''))
        else:
            raise ValueError(f"无法解析 completion 格式: {c}")

    pres_scores = []
    for pred, ref in zip(texts, answers):
        try:
            pred_items = set(extract_prescription_items(pred))
            ref_items  = set(extract_prescription_items(ref))

            pred_herbs = {h for h, _ in pred_items}
            ref_herbs  = {h for h, _ in ref_items}
            print("DEBUG pred_items:", pred_items)
            print("DEBUG ref_items: ", ref_items)
            match = len(pred_herbs & ref_herbs)
            total = len(ref_herbs)
            if match == 0:
                print("⚠️ 无交集，pred herbs:", pred_herbs)
                print("⚠️ 无交集，ref  herbs:", ref_herbs)
            pres_scores.append(match / total if total > 0 else 0.0)
        except Exception as e:
            print("prescription reward error:", e)
            pres_scores.append(0.0)
    print("pres_scores:", pres_scores)

    sim_scores = sim_model.predict(list(zip(texts, answers)))
    sim_scores = [(float(s) + 1) / 2 for s in sim_scores]
    print("sim_scores:", sim_scores)

    ppl_values = ppl_calculator.calculate(texts)
    ppl_scores = [1.0 / (1.0 + math.log(pv + 1)) for pv in ppl_values]
    print("ppl_scores:", ppl_scores)

    tag_scores = []
    for txt in texts:
        reasoning_open  = '<reasoning>' in txt
        reasoning_close = '</reasoning>' in txt
        answer_open     = '<answer>' in txt
        answer_close    = '</answer>' in txt
        reasoning_before_answer = txt.find('<reasoning>') < txt.find('<answer>') if reasoning_open and answer_open else False

        score = 0.0
        if reasoning_open: score += 0.2
        if reasoning_close: score += 0.2
        if answer_open: score += 0.2
        if answer_close: score += 0.2
        if reasoning_before_answer: score += 0.2

        tag_scores.append(score)
    print("tag_scores:", tag_scores)

    raw_scores = {
        'prescription': torch.tensor(pres_scores, dtype=torch.float32),
        'semantic':     torch.tensor(sim_scores,  dtype=torch.float32),
        'ppl':          torch.tensor(ppl_scores,  dtype=torch.float32),
        'tag':          torch.tensor(tag_scores,  dtype=torch.float32),
    }

    normed_scores = []
    for k in ['prescription', 'semantic', 'ppl', 'tag']:
        s = raw_scores[k]
        std = s.std()
        if std > 1e-3:
            mean = s.mean()
            s = (s - mean) / (std + 1e-8)
        normed_scores.append(s)

    normed_tensor = torch.stack(normed_scores, dim=0)
    print("normed scores:", normed_tensor.tolist())

    weights = torch.tensor([
        WEIGHTS['prescription'],
        WEIGHTS['semantic'],
        WEIGHTS['ppl'],
        WEIGHTS['tag'],
    ], dtype=torch.float32).unsqueeze(1)

    combined = (weights * normed_tensor).sum(dim=0)
    print("combined scores:", combined.tolist())

    return combined.tolist()









# --- Training Configuration ---
# Added tokenizer parameter to function signature as Trainer needs it
def configure_training(model, tokenizer, train_dataset, eval_dataset): # <--- 增加了 eval_dataset 参数
    """Configure the GRPO Trainer."""
    # Local directory name for saving checkpoints and final model.
    # This directory will be created INSIDE the container in the working directory (/app by default)
    # and will be synced to your local mapped directory /home/wangziyang/CM_GRPO_Qwen.
    local_output_dir_name = "Mistral-7B-Instruct-v0.2-GRPO-CMM_trained_checkpoints" # <--- Local save directory name

    per_device_train_batch_size = 1 # Batch size per GPU. Adjust if OutOfMemoryError occurs.
    gradient_accumulation_steps = 2 # Accumulate gradients over this many steps. Effective batch size = per_device_train_batch_size * gradient_accumulation_steps.
    total_steps = 1000 # Total number of training steps for the optimizer updates.
    num_checkpoints = 10 # Number of checkpoints to save throughout training.

    # Define training arguments using GRPOConfig
    training_args = GRPOConfig(
        use_vllm=False, # Set to True if vLLM is correctly installed in your container for training/generation
                       # Note: Using vLLM might require specific vLLM installation steps beyond basic pip installs.
                       # If vLLM is not fully set up, training might fail or be very slow.
                       # You might need to set this to False if vLLM is problematic.
        learning_rate=5e-6, # Learning rate for the optimizer
        adam_beta1=0.9,
        adam_beta2=0.99,
        weight_decay=0.1,
        warmup_ratio=0.1, # Fraction of total steps for linear warmup
        lr_scheduler_type="cosine", # Learning rate scheduler type
        optim="adamw_8bit", # Optimizer type (8-bit Adam for memory efficiency)
        logging_steps=1, # Log training metrics (loss, reward, etc.) every step
        bf16=is_bfloat16_supported(), # Use bfloat16 precision if hardware supports (recommended for modern GPUs)
        fp16=not is_bfloat16_supported(), # Otherwise use float16 precision
        per_device_train_batch_size=per_device_train_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        num_generations=2,
        max_prompt_length=256,         # prompt 最多 256 tokens
        max_completion_length=256,     # 期待生成最多 256 new tokens
        generation_kwargs={
            "max_new_tokens": 256,      # **只**限制新生成的部分
            "pad_token_id": tokenizer.eos_token_id
        },# Total training steps
        save_steps=int(total_steps // num_checkpoints), # Save checkpoint every N steps (calculated based on total_steps and num_checkpoints)
        max_grad_norm=0.1, # Gradient clipping norm
        report_to="none", # Disable reporting (e.g., to Wandb or TensorBoard), as you are offline
        
        output_dir=os.path.join("/app", local_output_dir_name), # <--- Set local output directory
        save_strategy="steps", # Save strategy based on steps
        # hub_model_id is primarily for Hub upload, but GRPOConfig requires a string ID.
        # Use the local directory name as a placeholder. It won't be used for network activity if push_to_hub is False.
        hub_model_id=local_output_dir_name, # <--- Use local name as ID placeholder (Required parameter)
        push_to_hub=False, # !!! IMPORTANT: Disable pushing to Hugging Face Hub !!!
    )

    # Initialize the GRPOTrainer
    trainer = GRPOTrainer(
        model=model, # The PEFT-wrapped model
        processing_class=tokenizer, # The tokenizer instance for handling text
        reward_funcs=[combined_reward_func], # List of reward functions (only one in this case)
        args=training_args, # Training arguments configured above
        train_dataset=train_dataset, # The training dataset
        eval_dataset=eval_dataset, # <--- 传入验证集，用于在训练过程中进行评估
    )
    return trainer

# --- Main Execution Function ---
def main():
    # 1. Environment setup and patches
    # Determine the device (GPU if available and CUDA is set up, otherwise CPU)
    # Note: Even with a GPU, if CUDA is not correctly configured in the container, torch.cuda.is_available() will be False.
    if torch.cuda.is_available():
        device = "cuda"
        print("CUDA available. Using GPU.")
        # Optional: Print GPU name for verification
        try:
            print(f"GPU Name: {torch.cuda.get_device_name(0)}")
        except Exception as e:
            print(f"Could not get GPU name: {e}")
    else:
        device = "cpu"
        print("CUDA not available. Using CPU. Training will be very slow.")
        print("Training on CPU is NOT recommended for this model size and task.")
        # return # Optional: Exit if no GPU is found, as CPU training is impractical


    # Attempt to install libraries (DISABLED - you install manually)
    # This entire try...except block for pip/apt installation is removed/commented out.


    # Apply Unsloth patch for RL training (needs to be done after importing Unsloth, before using FastLanguageModel extensively)
    apply_unsloth_patch()

    # 2. Load the base model and tokenizer, apply LoRA. (Uses local path)
    # Ensure local model path is correctly set inside load_model_and_tokenizer
    try:
        model, tokenizer = load_model_and_tokenizer()
        print("Model and tokenizer loaded successfully.")
    except Exception as e:
        print(f"❌ Fatal Error during model loading: {e}")
        print("Cannot proceed without a loaded model.")
        # traceback.print_exc() # Traceback printed inside load_model_and_tokenizer
        return # Exit if model loading fails

    dataset_path = "/app/data.json"  # <--- VERIFY THIS PATH based on your Docker run command
    # --------------------------------------------------------------------------
    try:
        train_dataset, eval_dataset, test_dataset = get_medical_dataset(dataset_path)
    except Exception as e:
         print(f"❌ Fatal Error during dataset loading: {e}")
         # traceback.print_exc() # Traceback printed inside get_medical_dataset
         return # Exit if dataset loading fails


    # Check if dataset loading was successful and not empty
    if train_dataset is None or len(train_dataset) == 0:
        print("Dataset loading failed or resulted in an empty training dataset. Cannot proceed with training. Exiting.")
        return # Exit if dataset is invalid


    # 4. Initialize the perplexity calculator (requires local model)
    # Ensure local perplexity model path is set inside PerplexityCalculator.__init__
    global perplexity_calculator # Declare as global so combined_reward_func can access it
    try:
        perplexity_calculator = PerplexityCalculator(device=device)
        print("Perplexity calculator initialized.")
    except Exception as e:
        print(f"❌ Fatal Error initializing PerplexityCalculator: {e}")
        print("Please ensure the local perplexity model is correctly mapped and accessible.")
        # traceback.print_exc() # Traceback printed inside PerplexityCalculator.__init__
        return # Exit if perplexity calculator fails to initialize


    # 5. Configure and initialize the Trainer
    # Pass model, tokenizer, and dataset to configure_training
    try:
        trainer = configure_training(model, tokenizer, train_dataset, eval_dataset) # <--- 传入 eval_dataset
        print("Trainer configured successfully.")
    except Exception as e:
        print(f"❌ Fatal Error configuring Trainer: {e}")
        print("Cannot proceed with training configuration.")
        traceback.print_exc()
        return # Exit if trainer configuration fails


    # 6. Start Training
    print("\n--- Starting Training ---")
    try:
        # The trainer will handle saving checkpoints and the final model in output_dir
        trainer.train()
        print("\n✅ Training finished successfully!")
        print(f"Model checkpoints and final state saved to directory: {os.path.join('/app', trainer.args.output_dir)}") # Indicate where saved
    except Exception as e: # Catch OutOfMemoryError and general Exception
        if "CUDA out of memory" in str(e):
             print(f"\n❌ Training failed: Out Of Memory Error: {e}")
             print("Please try reducing batch size, gradient accumulation steps, or generation parameters.")
             print("Or use a GPU with more memory.")
        else:
             print(f"\n❌ Training failed: An unexpected error occurred: {e}")
        print("Please review the error traceback.")
        traceback.print_exc() # Print full traceback for errors


# Entry point of the script
if __name__ == "__main__":
    main()
