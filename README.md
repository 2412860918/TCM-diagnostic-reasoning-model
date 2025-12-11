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

## 1. Directory Structure

```text
.
├── Ablation_study_code/      # Code and results for the ablation experiments 
├── Dataset_example/          # Training samples and test questions (examples)
├── Train_medical_llm/        # Training scripts for 8 models (GRPO + multi-dimensional rewards + LoRA) 
├── Evaluate_model_answer/    # Automated evaluation scripts + LLM-as-a-Judge
├── Results/                  # Experimental results of base models and fine-tuned models
└── gradio_UI                 # Gradio interface for reasoning-chain generation  
└── UI_1.png                  # Front-end interface (reasoning view) 
└── UI_1.png                  # Front-end interface (final answer view) 
└── requirements.txt          # Dependency list 
```

---

## 2. Data Description

`Dataset_example/` contains:
- Structured training samples in the Question–COT–Response format
- Test and comparison question sets used to ensure consistent inputs across the eight models

> The dataset was constructed from the clinical case collection The Stories of Classical Prescriptions in a Clinic. After data acquisition, all records underwent de-identification, terminology normalization, dosage standardization, structural conversion, quality control, and deduplication. The finalized dataset of 655 normalized cases was then split via stratified sampling into training, validation, and test sets with an 8∶1∶1 ratio.

---

## 3. Model and Training Overview

`Train_medical_llm/` provides training scripts for all eight base models.
To ensure fair comparison across models, it is recommended to keep:
- Identical data splits
- A unified prompting template
- A consistent decoding parameter range
- Aligned LoRA/GRPO hyperparameter settings

---

## 4. Environment Setup

### 4.1 Create a Conda Environment

```bash
conda create -n tcm-grpo python=3.10 -y
conda activate tcm-grpo
```

### 4.2 Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 5. Local Model Preparation（HuggingFace → Local）

All base models used in this study were downloaded from HuggingFace and run locally.
Prepare a local directory for your models, for example:

```text
/path/to/local_models/
├── Qwen2.5-14B-Instruct/
├── Qwen2.5-3B-Instruct/
├── Mistral-7B-Instruct/
...
```

> In all training and evaluation scripts, simply set model_name_or_path to the corresponding local path.

---

## 6. Training

Enter the training directory:

```bash
cd Train_medical_llm
```

Run the training script for the selected model:

```bash
python train_medical_llm_your_base_model.py   
```

> If you plan to train a custom base model, simply modify the model name and script filename accordingly.  
> For multiple models with separate scripts, you may include a “Model → Script → Output Directory” mapping table here for clarity.

---

## 7. Evaluation

Navigate to the evaluation directory:

```bash
cd ../Evaluate_model_answer
```

### 7.1 Automated Evaluation (Example)

```bash
python evaluate_auto_metrics.py  
```
> To evaluate the outputs of your fine-tuned models, first aggregate the generated results into a single file and update the evaluation script to point to that output path.
### 7.2 LLM-as-a-Judge Evaluation (Example)

```bash
python LLM_as_a_Judge.py --input 输入文件.json --model 模型名字 --out_prefix 输出前缀
```
> Add the large model you intend to use in the script, along with its corresponding URL or endpoint.
---

## 8. Result Description

The `Results/` directory stores:
- Outputs of all base models
- Outputs of models trained with GRPO + multi-dimensional rewards + LoRA
- Evaluation results from LLM-as-a-Judge
---

## 9. Gradio UI

The `gradio_UI/` folder provides an interactive interface for visualizing reasoning chains, supporting:
- Two-stage outputs:"Reasoning → Answer" 
- Adjustable decoding parameters such as temperature, top-p, and max tokens
- A demonstration-friendly interface for system presentation and case visualization

Run the UI with:

```bash
python gradio_UI.py
```

---

## 10. UI Screenshots


![Reasoning Interface](UI_1.png)
![Answer Interface](UI_2.png)


---



