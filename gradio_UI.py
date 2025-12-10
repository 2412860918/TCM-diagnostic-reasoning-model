import os
import re
from typing import List, Dict, Tuple
import torch
import gradio as gr
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

# ===== 路径配置（按你的环境） =====
BASE_MODEL = "your_base_model_path"  # 你的基座模型目录
ADAPTER_DIR = "your_model_path"  

# ===== 设备与精度 =====
USE_4BIT = False           # 4090 显存足够，通常不需要 4bit
DTYPE = torch.float16      # FP16 推理

load_kwargs = dict(
    dtype=DTYPE,           # 注意：使用 dtype，而不是 torch_dtype
    device_map="auto",
)

if USE_4BIT:
    # 可选：需要 bitsandbytes
    load_kwargs.update(
        dict(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=DTYPE,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )
    )

# ===== 加载 tokenizer（优先使用你 LoRA 目录的 chat_template）=====
print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(
    ADAPTER_DIR, trust_remote_code=True, use_fast=False
)

# ===== 加载基座 + LoRA 适配器 =====
print("Loading base model...")
base = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    trust_remote_code=True,
    **load_kwargs,
)

print("Loading LoRA adapter...")
model = PeftModel.from_pretrained(
    base, ADAPTER_DIR, is_trainable=False
)
model.eval()

# 如需合并权重（推理略快，显存足够时可打开）
# model = model.merge_and_unload()

# ===== 解析 <reasoning> 与 <answer> =====
_reason_pat = re.compile(r"<reasoning>(.*?)</reasoning>", re.S | re.IGNORECASE)
_answer_pat = re.compile(r"<answer>(.*?)</answer>", re.S | re.IGNORECASE)

# 一些常见“无标签”样式
_reason_headings = [
    r"^\s*reasoning\s*[:：]\s*", r"^\s*推理\s*[:：]\s*", r"^\s*思路\s*[:：]\s*"
]
_answer_headings = [
    r"^\s*answer\s*[:：]\s*", r"^\s*答案\s*[:：]\s*", r"^\s*结论\s*[:：]\s*"
]
_reason_starter = r"好的，我们来分析"  # 你要求的开头

def parse_ra(text: str) -> Tuple[str, str]:
    text = text or ""
    # ① XML 标签优先
    m1, m2 = _reason_pat.search(text), _answer_pat.search(text)
    if m1 or m2:
        reasoning = (m1.group(1) if m1 else "").strip()
        answer = (m2.group(1) if m2 else "").strip() or (text if not reasoning else "")
        return reasoning, answer

    # ② 识别 “Reasoning/Answer” 标题
    norm = text.strip()
    # 把常见标题换成统一标记，便于 split
    tmp = norm
    for p in _reason_headings:
        tmp = re.sub(p, "[[RA_REASON]]", tmp, flags=re.I|re.M)
    for p in _answer_headings:
        tmp = re.sub(p, "[[RA_ANSWER]]", tmp, flags=re.I|re.M)

    if "[[RA_ANSWER]]" in tmp:
        # 尝试按 [[RA_REASON]] 与 [[RA_ANSWER]] 切
        if "[[RA_REASON]]" in tmp:
            parts = re.split(r"\[\[RA_ANSWER\]\]", tmp, maxsplit=1)
            left = parts[0]
            reasoning = re.split(r"\[\[RA_REASON\]\]", left, maxsplit=1)[-1].strip()
            answer = parts[1].strip() if len(parts) > 1 else ""
            return reasoning, answer
        else:
            parts = re.split(r"\[\[RA_ANSWER\]\]", tmp, maxsplit=1)
            return parts[0].strip(), parts[1].strip() if len(parts) > 1 else ""

    # ③ 利用“好的，我们来分析”作为推理起点的启发式
    m = re.search(_reason_starter, norm)
    if m:
        # 尝试找到“处方/总结/答案”等词作为回答起点
        cut = re.search(r"(?:处方|方药|总结|答复|answer\s*[:：])", norm[m.start():], flags=re.I)
        if cut:
            i = m.start() + cut.start()
            return norm[m.start():i].strip(), norm[i:].strip()

    # ④ 实在不行：把整段当 answer（维持旧行为，避免丢内容）
    return "", text.strip()


def format_msg(reasoning: str, answer: str, show_reasoning: bool) -> str:
    blocks = []
    if show_reasoning and reasoning:
        # 先替换再拼接，避免 f-string 里的反斜杠问题
        reasoning_md = reasoning.replace("\n", "\n> ")
        blocks.append("> **Reasoning**\n>\n> " + reasoning_md)
    if answer:
        blocks.append("**Answer**\n\n" + answer)
    return "\n\n---\n\n".join(blocks) if blocks else "(no output)"

# ===== 对话模板 / 系统提示 =====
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




def build_messages(history: List[Dict[str, str]], user_query: str) -> List[Dict[str, str]]:
    # history 采用 OpenAI messages 结构：{"role": "...", "content": "..."}
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    msgs.extend(history)  # 追加历史
    msgs.append({"role": "user", "content": user_query})
    return msgs

# ===== 推理 =====
@torch.inference_mode()
def chat_one_turn(query: str,
                  chat_state: List[Dict[str, str]],
                  temperature: float,
                  top_p: float,
                  max_new_tokens: int,
                  repetition_penalty: float,
                  show_reasoning: bool):
    # 组装 messages
    messages = build_messages(chat_state, query.strip())

    # 使用 Qwen 的 chat template
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer([prompt], return_tensors="pt").to(model.device)

    gen_cfg = dict(
        do_sample=True,
        temperature=float(temperature),
        top_p=float(top_p),
        max_new_tokens=int(max_new_tokens),
        repetition_penalty=float(repetition_penalty),
        eos_token_id=tokenizer.eos_token_id,
    )

    output_ids = model.generate(**inputs, **gen_cfg)
    out_text = tokenizer.decode(output_ids[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)

    reasoning, answer = parse_ra(out_text)
    pretty = format_msg(reasoning, answer, show_reasoning)

    # 更新对话历史：写回完整 R/A 文本，保持下轮可继续
    chat_state += [
        {"role": "user", "content": query.strip()},
        {"role": "assistant", "content": f"<reasoning>{reasoning}</reasoning>\n<answer>{answer}</answer>"}
    ]
    return pretty, chat_state

def clear_state():
    return [], gr.update(value="")

# ===== Gradio UI（messages 格式）=====
with gr.Blocks(title="your_model(GRPO+LoRA) — TCM Chat", theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        "### your_model (GRPO+LoRA) — TCM Reasoning Chat\n"
        "- Output format: **Reasoning** then **Answer** (toggle-able)\n"
        "- Same prompt template & decoding params across comparisons"
    )
    with gr.Row():
        with gr.Column(scale=2):
            chatbot = gr.Chatbot(
                label="Dialogue",
                height=520,
                render_markdown=True,
                type="messages"  # 使用 openai-style messages
            )
            user_inp = gr.Textbox(label="Your question", placeholder="Enter a TCM case or question...", lines=3)
            with gr.Row():
                btn_send = gr.Button("Send", variant="primary")
                btn_clear = gr.Button("Clear")

        with gr.Column(scale=1):
            show_reasoning = gr.Checkbox(value=True, label="Show Reasoning (先展示推理)")
            temperature = gr.Slider(0.1, 1.5, value=0.7, step=0.05, label="Temperature")
            top_p = gr.Slider(0.1, 1.0, value=0.9, step=0.05, label="Top-p")
            max_new_tokens = gr.Slider(64, 2048, value=1024, step=16, label="Max new tokens")
            repetition_penalty = gr.Slider(1.0, 2.0, value=1.1, step=0.01, label="Repetition penalty")

    # 存放上下文（messages）
    state = gr.State([])

    # ---- 修复点：把 chatbot 当前 messages 作为输入传入，不再使用 get_value() ----
    def _submit(query, ui_msgs, chat_state, temperature, top_p, max_new_tokens,
                repetition_penalty, show_reasoning):
        if not query or not query.strip():
            return gr.update(), chat_state

        ui_msgs = ui_msgs or []
        # 回显用户消息
        ui_msgs.append({"role": "user", "content": query})

        # 模型生成
        pretty, new_state = chat_one_turn(
            query, chat_state, temperature, top_p, max_new_tokens,
            repetition_penalty, show_reasoning
        )

        # 回显助手消息
        ui_msgs.append({"role": "assistant", "content": pretty})
        return ui_msgs, new_state

    btn_send.click(
        _submit,
        inputs=[user_inp, chatbot, state, temperature, top_p, max_new_tokens, repetition_penalty, show_reasoning],
        outputs=[chatbot, state]
    )
    btn_clear.click(fn=clear_state, outputs=[state, user_inp]).then(lambda: [], outputs=chatbot)

if __name__ == "__main__":
    # 若需公网访问可加 share=True；Docker 请映射端口：-p 7860:7860
    demo.launch(server_name="0.0.0.0", server_port=7860)
