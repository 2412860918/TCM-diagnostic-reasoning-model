import numpy as np
import matplotlib.pyplot as plt

# 1. 数据
settings = ["Baseline", "-Struct", "-Semantic", "-Prescription", "-Readability"]
x = np.arange(len(settings))

pattern = [0.927, 0.896, 0.913, 0.911, 0.920]
formula = [0.900, 0.889, 0.890, 0.878, 0.895]
rouge  = [0.939, 0.922, 0.925, 0.893, 0.920]
bert   = [0.933, 0.923, 0.906, 0.918, 0.920]

metrics = {
    "Pattern_F1": pattern,
    "Formula_Top1": formula,
    "ROUGE_L_F1": rouge,
    "BERTScore_F1": bert,
}

markers = ["o", "s", "^", "D", "X"]
colors  = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]

# 2. 画图
fig, ax = plt.subplots(figsize=(7.0, 3.0), dpi=300)

for (name, values), m, c in zip(metrics.items(), markers, colors):
    ax.plot(
        x,
        values,
        marker=m,
        markersize=5,
        linewidth=1.8,
        label=name,
        color=c,
    )

# 横坐标：不旋转，不斜
ax.set_xticks(x)
ax.set_xticklabels(settings, rotation=0)

# 纵坐标：0.5 ~ 1.0
ax.set_ylabel("Score", fontsize=10)
ax.set_ylim(0.85, 1.0)

# 轴线、网格
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.4)

# 标题在上
ax.set_title(
    "Ablation Study on Rewards (Qwen2.5-14B-Instruct)",
    fontsize=11,
    pad=8,
)

# 图例在下，一行显示
ax.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, -0.20),
    ncol=len(metrics),
    fontsize=8,
    frameon=False,
)

# 上面给标题空间，下面给图例空间
fig.subplots_adjust(top=0.82, bottom=0.30)

fig.savefig("ablation_rewards_line_final.png", bbox_inches="tight")
fig.savefig("ablation_rewards_line_final.pdf", bbox_inches="tight")
plt.close(fig)
