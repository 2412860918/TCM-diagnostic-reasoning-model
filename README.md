# 基于强化学习的中医辨证论治推理链生成（GRPO+多维奖励函数 + LoRA）

本项目为论文《基于强化学习的中医辨证论治推理链生成研究》的实验复现与工程化实现。  
目标是让大语言模型在中医医案场景中**稳定生成结构化、可解释、可评估**的推理链与处方建议。

项目核心思路：
- 将医案整理为 **Question–COT–Response** 三元组。
- 训练时以 **Question** 作为条件输入，通过**多维奖励**对模型输出进行约束与优化。
- 使用 **LoRA** 进行参数高效微调，并采用 **GRPO** 强化学习方法提升：
  - 结构合规性
  - 语义一致性
  - 语言可读性
  - 处方/方证一致性

---

## 1. 目录结构

```text
.
├── Dataset_example/          # 训练数据 + 测试问题（样例）
├── Train_medical_llm/        # 8 个模型训练代码（GRPO +多维奖励函数+ LoRA）
├── Evaluate_model_answer/    # 自动化评估 + LLM-as-a-Judge 脚本
├── Results/                  # 基座模型 & 训练后模型所有实验结果
├── gradio_UI/                # Gradio 推理链对话界面
└── requirements.txt          # 依赖列表
```

---

## 2. 数据说明（简述）

`Dataset_example/` 中包含：
- 训练用结构化样本（Question–COT–Response）
- 测试/对比用问题集样本（保证 8 模型比较时输入一致）

-本研究从《卫生室的经方故事》医案集中完成数据收集，随后依次经过信息脱敏、术语规范化、剂量换算、数据结构化以及质控与去重等步骤完成数据处理，最终采用分层抽样将规范化后的 655 条病例按 8∶1∶1 划分为训练集、验证集和测试集。

---

## 3. 模型与训练概览

`Train_medical_llm/` 提供 8 个基座模型的训练脚本。  
为保证公平对比，建议保持：
- 相同数据划分
- 相同提示模板
- 相同解码参数范围
- 相同 LoRA/GRPO 关键超参口径

---

## 4. 环境准备

### 4.1 创建 Conda 环境

```bash
conda create -n tcm-grpo python=3.10 -y
conda activate tcm-grpo
```

### 4.2 安装依赖

```bash
pip install -r requirements.txt
```

---

## 5. 本地模型准备（HuggingFace → Local）

本研究训练的基座模型均从 HuggingFace 下载到本地使用。  
请准备本地模型目录，例如：

```text
/path/to/local_models/
├── Qwen2.5-14B-Instruct/
├── Qwen2.5-3B-Instruct/
├── Mistral-7B-Instruct/
...
```

训练/评测脚本中将 `model_name_or_path` 指向本地路径即可。

---

## 6. 训练

进入训练目录：

```bash
cd Train_medical_llm
```

按你的实际入口脚本运行（示例）：

```bash
python train_grpo_lora.py   --model_name_or_path /path/to/local_models/Qwen2.5-14B-Instruct   --train_file ../Dataset_example/train.json   --val_file   ../Dataset_example/val.json   --output_dir ../Results/Qwen2.5-14B-GRPO-LoRA
```

> 请将 `train_grpo_lora.py` 与数据文件名替换为你目录中的真实脚本/文件。  
> 若 8 个模型分别对应不同脚本，也可以在此处列一个“模型→脚本→输出目录”的对应表。

---

## 7. 评测

进入评测目录：

```bash
cd ../Evaluate_model_answer
```

### 7.1 自动化评估（示例）

```bash
python evaluate_auto_metrics.py   --pred_path ../Results/Qwen2.5-14B-GRPO-LoRA/predictions.json   --gold_path ../Dataset_example/test.json   --save_dir  ../Results/Qwen2.5-14B-GRPO-LoRA
```

### 7.2 LLM-as-a-Judge 评估（示例）

```bash
python llm_judge.py   --pred_path ../Results/Qwen2.5-14B-GRPO-LoRA/predictions.json   --save_path ../Results/Qwen2.5-14B-GRPO-LoRA/judge_scores.json
```

---

## 8. 结果说明

`Results/` 中保存：
- 基座模型结果
- GRPO + LoRA 训练后结果
- 自动化评估输出
- 大模型评估输出
- 消融/对比图表（如有）

建议你固定常用文件名，方便论文引用与审稿复核，例如：
- `predictions.json`
- `auto_metrics.json`
- `judge_scores.json`
- `ablation_*.json`
- `*.png`

---

## 9. Gradio UI

`gradio_UI/` 提供一个对话式推理链展示界面，支持：
- “Reasoning → Answer” 两段式输出
- 温度、Top-p、Max tokens、重复惩罚等参数可调
- 用于论文系统展示与案例可视化

运行方式：

```bash
cd ../gradio_UI
python app.py
```

---

## 10. UI 截图（可选）

将你的截图放入仓库，例如：

```text
gradio_UI/assets/ui_demo.png
```

然后在此处引用：

```md
![TCM Reasoning Chat UI](gradio_UI/assets/ui_demo.png)
```

---

## 11. 复现建议

- 固定随机种子
- 记录关键超参（batch size、lr、max_len、num_generations、reward weights 等）
- 保持 8 模型对比时的提示模板与解码口径一致

---


