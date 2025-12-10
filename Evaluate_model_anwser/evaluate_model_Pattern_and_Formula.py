import os
import json
import argparse
import pandas as pd

def parse_terms(text: str) -> set:
    if not text:
        return set()
    # 同原脚本的解析思想：统一为 '、' 分隔，再strip去空
    text = text.replace('兼有', '、').replace('合', '、').replace('，', '、').replace(',', '、').replace('/', '、')
    return {t.strip() for t in text.split('、') if t.strip()}

def evaluate_file(file_path: str):
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError) as e:
        print(f"跳过文件 {file_path}: {e}")
        return None

    if not data:
        print(f"文件为空，跳过: {file_path}")
        return None

    pattern_acc_exact = 0
    pattern_precisions, pattern_recalls, pattern_f1s = [], [], []
    formula_top1_strict = 0
    formula_topk_partial = 0
    total = len(data)

    for item in data:
        gt_patterns = parse_terms(item.get("Ground_Truth_Pattern", ""))
        pd_patterns = parse_terms(item.get("Predicted_Pattern", ""))

        if gt_patterns == pd_patterns:
            pattern_acc_exact += 1

        tp = len(gt_patterns & pd_patterns)
        precision = tp / len(pd_patterns) if len(pd_patterns) > 0 else 0.0
        recall = tp / len(gt_patterns) if len(gt_patterns) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        pattern_precisions.append(precision)
        pattern_recalls.append(recall)
        pattern_f1s.append(f1)

        gt_formulas = parse_terms(item.get("Ground_Truth_Formula", ""))
        pd_formulas = parse_terms(item.get("Predicted_Formula", ""))

        if gt_formulas == pd_formulas:
            formula_top1_strict += 1
        if gt_formulas & pd_formulas:
            formula_topk_partial += 1

    return {
        "total_samples": total,
        "pattern_accuracy_subset_exact": pattern_acc_exact / total,
        "pattern_precision_avg": sum(pattern_precisions) / total,
        "pattern_recall_avg": sum(pattern_recalls) / total,
        "pattern_f1_avg": sum(pattern_f1s) / total,
        "formula_top1_strict": formula_top1_strict / total,
        "formula_topk_partial": formula_topk_partial / total,
    }

def main():
    parser = argparse.ArgumentParser(description="Evaluate Pattern & Formula and save CSV to results/")
    parser.add_argument("--dir", default="Evaluation_Pattern_and_Formula",
                        help="Directory containing 'Evaluation_Pattern_and_Formula*.json' files.")
    parser.add_argument("--csv", default="results/Optimized_pattern_and_formula_scores.csv",
                        help="CSV output path (folder will be created if missing).")
    args = parser.parse_args()

    directory_path = args.dir
    csv_out = args.csv

    if not os.path.isdir(directory_path):
        print(f"错误: 目录 '{directory_path}' 不存在。")
        return

    files = sorted([
        f for f in os.listdir(directory_path)
        if f.startswith("Evaluation_Pattern_and_Formula") and f.endswith(".json")
    ])

    if not files:
        print("未找到以 'Evaluation_Pattern_and_Formula' 开头的 JSON 文件。")
        return

    rows = []
    for fname in files:
        fpath = os.path.join(directory_path, fname)
        print(f"正在处理: {fname} ...")
        metrics = evaluate_file(fpath)
        if metrics is None:  # 解析失败或空文件
            continue
        rows.append({
            "filename": fname,
            **metrics
        })

    if not rows:
        print("没有可写入CSV的结果。")
        return

    os.makedirs(os.path.dirname(csv_out), exist_ok=True)
    df = pd.DataFrame(rows, columns=[
        "filename",
        "total_samples",
        "pattern_accuracy_subset_exact",
        "pattern_precision_avg",
        "pattern_recall_avg",
        "pattern_f1_avg",
        "formula_top1_strict",
        "formula_topk_partial",
    ])
    df.to_csv(csv_out, index=False, encoding="utf-8-sig")
    print(f"CSV 已保存到: {csv_out}")

if __name__ == "__main__":
    main()