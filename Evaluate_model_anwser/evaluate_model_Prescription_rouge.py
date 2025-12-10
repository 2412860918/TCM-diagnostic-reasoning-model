import os
import json
import re
import argparse
import pandas as pd
from rouge_score import rouge_scorer

def preprocess_text(text):
    if not isinstance(text, str):
        return ""
    synonyms = {
        '黄附片': '附子', '淡附片': '附子', '附片': '附子',
        '生龙骨': '龙骨', '生牡蛎': '牡蛎',
        '红参': '人参',
        '鸡内金': '内金',
        '酸枣仁': '枣仁',
        '牡丹皮': '丹皮',
        '川贝母': '贝母',
        '生地黄': '生地',
        '麦门冬': '麦冬',
        '壁虎': '守宫',
        '守宫三七散': '守宫三七粉'
    }
    text = re.sub(r'[（\(][^）\)]*[）\)]', '', text)
    for key, value in synonyms.items():
        text = text.replace(key, value)
    text = re.sub(r'[g克，、。\n]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def calculate_rouge_scores_for_file(filepath):
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError) as e:
        print(f"Error processing file {filepath}: {e}")
        return None

    if not data:
        print(f"Skipping empty file: {filepath}")
        return None

    scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
    results = []
    for item in data:
        reference_raw = item.get("prescription")
        candidate_raw = item.get("model_prescription")
        if not reference_raw or not candidate_raw:
            continue
        reference_text = preprocess_text(reference_raw)
        candidate_text = preprocess_text(candidate_raw)
        scores = scorer.score(reference_text, candidate_text)
        results.append({
            'rouge1_p': scores['rouge1'].precision, 'rouge1_r': scores['rouge1'].recall, 'rouge1_f': scores['rouge1'].fmeasure,
            'rouge2_p': scores['rouge2'].precision, 'rouge2_r': scores['rouge2'].recall, 'rouge2_f': scores['rouge2'].fmeasure,
            'rougeL_p': scores['rougeL'].precision, 'rougeL_r': scores['rougeL'].recall, 'rougeL_f': scores['rougeL'].fmeasure,
        })
    if not results:
        print(f"No valid items to score in file: {filepath}")
        return None

    df = pd.DataFrame(results)
    return {
        'num_scored_items': len(df),
        'rouge1_p': df['rouge1_p'].mean(),
        'rouge1_r': df['rouge1_r'].mean(),
        'rouge1_f': df['rouge1_f'].mean(),
        'rouge2_p': df['rouge2_p'].mean(),
        'rouge2_r': df['rouge2_r'].mean(),
        'rouge2_f': df['rouge2_f'].mean(),
        'rougeL_p': df['rougeL_p'].mean(),
        'rougeL_r': df['rougeL_r'].mean(),
        'rougeL_f': df['rougeL_f'].mean(),
    }

def main():
    parser = argparse.ArgumentParser(description="Evaluate all JSON files and save CSV to results/")
    parser.add_argument("--dir", default="Prescription_Evaluation",
                        help="Directory containing 'Prescription_Evaluation_*.json' files.")
    parser.add_argument("--csv", default="results/Base_prescription_scores.csv",
                        help="CSV output path (folder will be created if missing).")
    args = parser.parse_args()

    directory_path = args.dir
    csv_out = args.csv

    if not os.path.isdir(directory_path):
        print(f"错误: 目录 '{directory_path}' 不存在。")
        return

    files_to_evaluate = sorted([
        f for f in os.listdir(directory_path)
        if f.startswith("Prescription_Evaluation_") and f.endswith(".json")
    ])
    if not files_to_evaluate:
        print("在指定目录下未找到符合条件的JSON文件。")
        print("文件名应以 'Prescription_Evaluation_' 开头并以 '.json' 结尾。")
        return

    rows = []
    for filename in files_to_evaluate:
        full_path = os.path.join(directory_path, filename)
        print(f"正在处理: {filename}...")
        metrics = calculate_rouge_scores_for_file(full_path)
        if metrics is None:
            continue
        row = {'filename': filename, **metrics}
        rows.append(row)

    if not rows:
        print("没有可写入CSV的结果。")
        return

    os.makedirs(os.path.dirname(csv_out), exist_ok=True)
    df_out = pd.DataFrame(rows, columns=[
        'filename',
        'num_scored_items',
        'rouge1_f', 'rouge1_p', 'rouge1_r',
        'rouge2_f', 'rouge2_p', 'rouge2_r',
        'rougeL_f', 'rougeL_p', 'rougeL_r'
    ])

    # sort columns to a consistent order (f, p, r for each)
    df_out.to_csv(csv_out, index=False, encoding='utf-8-sig')
    print(f"CSV已保存到: {csv_out}")

if __name__ == "__main__":
    main()