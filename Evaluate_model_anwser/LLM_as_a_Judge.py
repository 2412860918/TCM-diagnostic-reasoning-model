# -*- coding: utf-8 -*-
"""
改进版：可限制评估条数 (--max_items)，防止 prompt 过长导致 400。
"""

import os, re, json, argparse, requests

def build_prompt(data):
    """把所有问题和回答拼接成一个整体文本"""
    content = "\n\n".join(
        [f"【题目{idx+1}】\n{item.get('Question','')}\n【模型回答】\n{item.get('Model_Response','')}" for idx, item in enumerate(data)]
    )

    prompt = f"""
你是一名中医推理与方证分析专家。整体回答质量较高，请依据下列宽松标尺给出四个维度的平均分：
- 9.6–10：卓越，极少见；
- 9.2–9.5：优良，临床可直接参考；
- 8.9–9.1：正常合格水平；
- 低于 8.8 仅在出现明显逻辑或处方方向性错误时使用。


仅输出四行：
辨证逻辑性：X.X
方证匹配度：X.X
推理清晰度：X.X
表达专业性：X.X

以下是题目与模型回答：
{content}
"""
    return prompt.strip()


def call_openrouter(model, prompt, api_key, timeout=300):
    url = "your-openrouter-endpoint-url"
    headers = {
        "Authorization": f"Bearer {api_key.strip()}",
        "Content-Type": "application/json",
        "Accept": "application/json",
        "X-Title": "TCM-Model-Eval",
        "HTTP-Referer": "https://localhost"
    }
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0
    }
    r = requests.post(url, headers=headers, json=payload, timeout=timeout)
    if r.status_code != 200:
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
    return r.json()["choices"][0]["message"]["content"].strip()


def extract_scores(txt):
    """从文本中提取分数"""
    scores = {}
    for metric in ["辨证逻辑性", "方证匹配度", "推理清晰度", "表达专业性"]:
        m = re.search(rf"{metric}[:：]?\s*(\d+(?:\.\d+)?)", txt)
        scores[metric] = float(m.group(1)) if m else None
    return scores


def main():
    parser = argparse.ArgumentParser(description="平均分评估脚本（支持 --max_items）")
    parser.add_argument("--input", required=True)
    parser.add_argument("--model", default="your-openrouter-model-name")
    parser.add_argument("--out_prefix", default="your_model_eval")
    parser.add_argument("--max_items", type=int, default=0, help="限制题目数量（防止超长400）")
    args = parser.parse_args()

    api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        print("❌ 请先设置 OPENROUTER_API_KEY")
        return

    with open(args.input, "r", encoding="utf-8") as f:
        all_data = json.load(f)

    data = all_data if args.max_items <= 0 else all_data[:args.max_items]

    prompt = build_prompt(data)
    print(f"🚀 正在向模型发送请求（共 {len(data)} 条题目）...")

    try:
        content = call_openrouter(args.model, prompt, api_key)
        print("\n=== 模型原始输出 ===")
        print(content)
    except Exception as e:
        print("❌ 模型调用失败：", e)
        return

    scores = extract_scores(content)
    print("\n=== 四个指标平均分 ===")
    for k, v in scores.items():
        print(f"{k}：{v if v is not None else '未识别'} 分")

    with open(f"{args.out_prefix}_avg_results.json", "w", encoding="utf-8") as f:
        json.dump({"raw": content, "scores": scores}, f, ensure_ascii=False, indent=2)
    print(f"\n✅ 结果已保存至 {args.out_prefix}_avg_results.json")


if __name__ == "__main__":
    main()
