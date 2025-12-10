import json
import evaluate
import numpy as np
import os
import re  # 导入正则表达式库用于清理标签
import csv
import datetime

# --- 配置文件路径 ---
GOOD_ANSWER_FILE = 'test.json'
QWEN_ANSWER_FILE = 'result/Base_B_Model_test_question_anwser/test_question_anwser_Qwen2.5-0.5B-Chat.json'

# 指定BERT模型名称或本地路径
MODEL_NAME_OR_PATH = 'bert-base-chinese'

# 明确指定使用 GPU，如果可用
DEVICE = 'cuda' if (hasattr(evaluate, 'device_is_available') and evaluate.device_is_available('cuda')) else 'cpu'
print(f"BERTScore 将在设备: {DEVICE} 上运行。")

# --- 加载数据函数 ---
def load_json_data(filepath):
    """加载JSON文件数据"""
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            return json.load(f)
    except FileNotFoundError:
        print(f"错误：文件未找到 - {filepath}")
        return None
    except json.JSONDecodeError:
        print(f"错误：JSON解析失败 - {filepath}")
        return None

# --- 文本清理函数 ---
def clean_text(text):
    """移除特定的XML/HTML标签"""
    # 移除 <reasoning> 和 </reasoning> 标签
    text = re.sub(r'<reasoning>', '', text)
    text = re.sub(r'</reasoning>', '', text)
    # 移除 <answer> 和 </answer> 标签
    text = re.sub(r'<answer>', '', text)
    text = re.sub(r'</answer>', '', text)
    # 移除 <reasoning></reasoning> 和 <answer></answer> 之间的内容
    text = re.sub(r'<reasoning>.*?</reasoning>', '', text, flags=re.DOTALL)
    text = re.sub(r'<answer>.*?</answer>', '', text, flags=re.DOTALL)

    answer_match = re.search(r'<answer>(.*?)</answer>', text, re.DOTALL)
    if answer_match:
        return answer_match.group(1).strip()

    text = re.sub(r'<[^>]+>', '', text)
    return text.strip()

# --- 主执行逻辑 ---
if __name__ == "__main__":
    good_answers_data = load_json_data(GOOD_ANSWER_FILE)
    qwen_answers_data = load_json_data(QWEN_ANSWER_FILE)

    if good_answers_data is None or qwen_answers_data is None:
        exit()

    references = []
    candidates = []
    questions = []

    # 将 good_answer.json 的数据按问题映射
    good_answer_map = {item["Question"]: item for item in good_answers_data}

    # 遍历 Qwen 模型的回复
    for qwen_item in qwen_answers_data:
        question = qwen_item["Question"]
        model_response_raw = qwen_item["Model_Response"]

        if question in good_answer_map:
            good_item = good_answer_map[question]

            # 拼接参考文本
            cleaned_cot = re.sub(r'<reasoning>.*?</reasoning>', '', good_item["Complex_CoT"], flags=re.DOTALL)
            cleaned_cot = re.sub(r'<[^>]+>', '', cleaned_cot).strip()
            cleaned_response = re.sub(r'<[^>]+>', '', good_item["Response"]).strip()
            reference_final = cleaned_cot + "\n" + cleaned_response

            # 清理模型输出
            candidate_final = clean_text(model_response_raw)

            references.append(reference_final)
            candidates.append(candidate_final)
            questions.append(question)
        else:
            print(f"警告：问题 '{question}' 在 '{GOOD_ANSWER_FILE}' 中未找到，跳过此项。")

    if not references:
        print("没有匹配的问题和答案对可以进行BERTScore计算。")
    else:
        print(f"成功匹配 {len(references)} 个问题和答案对。")
        print(f"正在加载 BERTScore metric (使用模型: {MODEL_NAME_OR_PATH}, 设备: {DEVICE})...")

        # 加载 BERTScore metric
        bertscore = evaluate.load("bertscore")

        # 计算 BERTScore
        results = bertscore.compute(
            predictions=candidates,
            references=references,
            model_type=MODEL_NAME_OR_PATH,
            lang="zh",
            device=DEVICE,
            verbose=True
        )

        # 平均分数
        avg_precision = np.mean(results['precision'])
        avg_recall = np.mean(results['recall'])
        avg_f1 = np.mean(results['f1'])

        print("\n--- BERTScore 平均结果 ---")
        print(f"Precision (P): {avg_precision:.4f}")
        print(f"Recall (R):    {avg_recall:.4f}")
        print(f"F1 Score (F1): {avg_f1:.4f}")

        # --- 保存到 CSV ---
        os.makedirs("results", exist_ok=True)
        summary_csv = os.path.join("results_a", "test_question_anwser_Qwen2.5-0.5B-Chat.json")

        row = {
            "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "model": os.path.splitext(os.path.basename(QWEN_ANSWER_FILE))[0],
            "n": len(references),
            "avg_precision": avg_precision,
            "avg_recall": avg_recall,
            "avg_f1": avg_f1,
            "missing_questions": len(qwen_answers_data) - len(references)
        }

        file_exists = os.path.exists(summary_csv)
        with open(summary_csv, "a", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=["timestamp","model","n","avg_precision","avg_recall","avg_f1","missing_questions"]
            )
            if not file_exists:
                writer.writeheader()
            writer.writerow(row)

        print(f"[Done] 已将结果保存到 {summary_csv}")
