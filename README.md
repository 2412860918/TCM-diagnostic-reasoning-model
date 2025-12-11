# Generating Interpretable Clinical Reasoning Chains in TCM via Group Relative Policy Optimization and Multi-Dimensional Rewards

This project reproduces and engineers the experiments of the paper “Generating Interpretable Clinical Reasoning Chains in TCM via Group Relative Policy Optimization and Multi-Dimensional Rewards.”
Its goal is to enable large language models to **consistently generate structured, interpretable, and evaluable** reasoning chains and prescription recommendations in real TCM clinical-case scenarios.

The core idea of the project is as follows:
- Clinical cases are reformatted into **Question–COT–Response** triplets, which serve as the fundamental training units for the model.
- During training, **Question** is provided as the conditional input, and the model’s output is constrained and optimized through**multi-dimensional rewards**.
- Parameter-efficient tuning is performed using **LoRA** , while **GRPO** reinforcement learning is employed to enhance:
  - Prescription consistency
  - Semantic coherence
  - Linguistic readability
  - Structural compliance

---

## 1. 目录结构

```text
.
├── Ablation_study_code/      # 消融实验代码及结果
├── Dataset_example/          # 训练数据 + 测试问题（样例）
├── Train_medical_llm/        # 8 个模型训练代码（GRPO +多维奖励函数+ LoRA）
├── Evaluate_model_answer/    # 自动化评估 + LLM-as-a-Judge 脚本
├── Results/                  # 基座模型 & 训练后模型所有实验结果
└── gradio_UI                 # Gradio 推理链对话界面
└── requirements.txt          # 依赖列表
└── UI_1.png                  # 前端界面（主要展示推理）
└── UI_1.png                  # 前端界面（主要展示答案）
└── requirements.txt          # 依赖列表
```

---

## 2. 数据说明

`Dataset_example/` 中包含：
- 训练用结构化样本（Question–COT–Response）
- 测试/对比用问题集样本（保证 8 模型比较时输入一致）

> 本研究从《卫生室的经方故事》医案集中完成数据收集，随后依次经过信息脱敏、术语规范化、剂量换算、数据结构化以及质控与去重等步骤完成数据处理，最终采用分层抽样将规范化后的 655 条病例按 8∶1∶1 划分为训练集、验证集和测试集。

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

> 训练/评测脚本中将 `model_name_or_path` 指向本地路径即可。

---

## 6. 训练

进入训练目录：

```bash
cd Train_medical_llm
```

运行训练模型代码：

```bash
python train_medical_llm_your_base_model.py   
```

> 如果你需要训练自己的基座模型，你可以修改代码的模型和文件名。  
> 如果你有很多个模型分别对应不同脚本，也可以在此处列一个“模型→脚本→输出目录”的对应表。

---

## 7. 评测

进入评测目录：

```bash
cd ../Evaluate_model_answer
```

### 7.1 自动化评估（示例）

```bash
python evaluate_auto_metrics.py  
```
>如果需要将你训练后模型的输出进行评估，请将模型输出整理在一起并将代码评估文件路径改成模型输出的文件路径
### 7.2 LLM-as-a-Judge 评估（示例）

```bash
python LLM_as_a_Judge.py --input 输入文件.json --model 模型名字 --out_prefix 输出前缀
```
>请在代码中添加你需要用的大模型，以及它的url
---

## 8. 结果说明

`Results/` 中保存：
- 基座模型结果
- GRPO +多维奖励函数+ LoRA 训练后结果
- 大模型评估输出
---

## 9. Gradio UI

`gradio_UI/` 提供一个对话式推理链展示界面，支持：
- “Reasoning → Answer” 两段式输出
- 温度、Top-p、Max tokens等参数可调
- 用于论文系统展示与案例可视化

运行方式：

```bash
python gradio_UI.py
```

---

## 10. UI 截图


![推理链展示界面](UI_1.png)
![推理链展示界面](UI_2.png)


---



