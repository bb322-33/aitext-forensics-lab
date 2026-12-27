"""对比图表生成（matplotlib，自动使用 Windows 中文字体）。"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score, roc_curve  # noqa: E402

from .paths import FIGURES_DIR  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 110

CONDITION_CN = {
    "original": "原始文本",
    "synonym": "同义词替换",
    "restructure": "句式重组",
    "colloquial": "口语化",
    "typo": "低频误写",
    "llm_paraphrase": "LLM深度改写",
}
DETECTOR_CN = {
    "rule_rubric": "规则风格",
    "tfidf_lr": "TF-IDF+LR",
    "stylo_rf": "风格随机森林",
    "hf_roberta_zh": "中文RoBERTa",
    "llm_judge": "LLM评审",
}
CONDITION_ORDER = ["original", "synonym", "restructure", "colloquial", "typo", "llm_paraphrase"]
COLOR_AI = "#d95f02"
COLOR_HUMAN = "#1b9e77"
COLOR_MAIN = "#377eb8"


def _save(fig, name: str) -> Path:
    path = FIGURES_DIR / name
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def detector_label(name: str) -> str:
    return DETECTOR_CN.get(name, name)


def condition_label(name: str) -> str:
    return CONDITION_CN.get(name, name)


def plot_clean_metrics(clean: pd.DataFrame, cohort: str = "all_heldout_eval") -> Optional[Path]:
    df = clean[clean["cohort"] == cohort]
    if df.empty:
        df = clean[clean["cohort"] == "hc3_test"]
    if df.empty:
        return None
    metrics = [("precision", "精确率"), ("recall", "召回率"), ("f1", "F1"), ("fpr", "误报率FPR")]
    detectors = df["detector"].tolist()
    x = np.arange(len(detectors))
    width = 0.2
    fig, ax = plt.subplots(figsize=(10, 5.2))
    for i, (key, label) in enumerate(metrics):
        vals = df[key].astype(float).to_numpy()
        bars = ax.bar(x + (i - 1.5) * width, vals, width, label=label)
        ax.bar_label(bars, fmt="%.2f", fontsize=8, padding=1)
    ax.set_xticks(x)
    ax.set_xticklabels([detector_label(d) for d in detectors])
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("指标值")
    ax.set_title("各检测器在留出评测集上的基础表现（阈值在验证集按 FPR≈10% 校准）")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.08))
    ax.grid(axis="y", alpha=0.3)
    return _save(fig, "fig01_clean_metrics.png")


def plot_attack_asr_heatmap(attack: pd.DataFrame) -> Optional[Path]:
    if attack.empty:
        return None
    pivot = attack.pivot_table(index="detector", columns="condition",
                               values="asr_conditional", aggfunc="mean")
    cols = [c for c in CONDITION_ORDER if c in pivot.columns]
    pivot = pivot[cols]
    fig, ax = plt.subplots(figsize=(10, 0.7 * len(pivot) + 2.2))
    data = pivot.to_numpy(dtype=float)
    cmap = plt.get_cmap("OrRd").copy()
    cmap.set_bad(color="#eef0f2")
    im = ax.imshow(np.ma.masked_invalid(data), cmap=cmap, vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([condition_label(c) for c in cols], rotation=20, ha="right")
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels([detector_label(d) for d in pivot.index])
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            v = data[i, j]
            if np.isnan(v):
                ax.text(j, i, "–", ha="center", va="center", color="#8a9099", fontsize=10)
            else:
                ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                        color="white" if v > 0.55 else "black", fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02,
                 label="条件 ASR：改前已检出的 AI 中改后漏检比例（– 表示基线检出为 0）")
    ax.set_title("规避手段 × 检测器：条件攻击成功率（仅统计改前被检出的样本）")
    return _save(fig, "fig02_attack_asr_heatmap.png")


def plot_score_shift(det_df: pd.DataFrame) -> Optional[Path]:
    ai = det_df[(det_df["label"] == "ai") & det_df["score"].notna()].copy()
    base_mask = ((ai["source"] == "hc3") & (ai["split"] == "test")) | (ai["source"] == "llm_generated")
    ai = ai[base_mask]
    detectors = [d for d in ["rule_rubric", "tfidf_lr", "stylo_rf", "hf_roberta_zh", "llm_judge"]
                 if d in set(ai["detector"])]
    conds = [c for c in CONDITION_ORDER if c in set(ai["condition"])]
    if not detectors or not conds:
        return None
    fig, axes = plt.subplots(1, len(detectors), figsize=(4.6 * len(detectors), 4.8), sharey=True)
    if len(detectors) == 1:
        axes = [axes]
    for ax, det in zip(axes, detectors):
        data = [ai[(ai["detector"] == det) & (ai["condition"] == c)]["score"].astype(float).to_numpy()
                for c in conds]
        bp = ax.boxplot(data, tick_labels=[condition_label(c) for c in conds], showmeans=True,
                        meanprops={"marker": "D", "markerfacecolor": "white", "markeredgecolor": "black"})
        thr_rows = ai[ai["detector"] == det]
        if not thr_rows.empty:
            thr = float(thr_rows["threshold"].iloc[0])
            ax.axhline(thr, color="red", ls="--", lw=1, label=f"判 AI 阈值 {thr:.2f}")
        ax.set_title(detector_label(det))
        ax.set_ylim(-0.03, 1.05)
        ax.tick_params(axis="x", rotation=35)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8, loc="upper right")
    axes[0].set_ylabel("检测器给出的 P(AI) 分数")
    fig.suptitle("不同规避手段下 AI 样本检测分数分布（留出评测集）", y=1.02)
    return _save(fig, "fig03_score_shift_boxplot.png")


def plot_burstiness_scatter(features_df: pd.DataFrame) -> Optional[Path]:
    if features_df.empty:
        return None
    fig, ax = plt.subplots(figsize=(9.5, 6))
    for label, color, marker in (("human", COLOR_HUMAN, "o"), ("ai", COLOR_AI, "^")):
        sub = features_df[features_df["label"] == label]
        ax.scatter(sub["sent_len_cv"], sub["ai_phrase_per_100"], s=28, alpha=0.65,
                   c=color, marker=marker, label=f"{'人类' if label=='human' else 'AI'}文本（n={len(sub)}）")
    ax.set_xlabel("句长变异系数（Burstiness，越低越整齐）")
    ax.set_ylabel("AI 套话密度（次/百字）")
    ax.set_title("人类 vs AI 文本的二维风格分布（全部样本）")
    ax.legend()
    ax.grid(alpha=0.3)
    return _save(fig, "fig04_burstiness_scatter.png")


def plot_watermark_decay(wm: pd.DataFrame) -> Optional[Path]:
    if wm.empty:
        return None
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
    for length in sorted(wm["length"].unique()):
        w = wm[(wm["condition"] == "watermarked") & (wm["length"] == length)].sort_values("edit_rate")
        n = wm[(wm["condition"] == "null") & (wm["length"] == length)].sort_values("edit_rate")
        ax1.plot(w["edit_rate"] * 100, w["mean_z"], marker="o", label=f"水印流 T={length}")
        ax1.plot(n["edit_rate"] * 100, n["mean_z"], marker="x", ls="--", alpha=0.6,
                 label=f"零假设 T={length}")
        ax2.plot(w["edit_rate"] * 100, w["detect_rate"], marker="o", label=f"T={length}")
    ax1.axhline(4.0, color="red", ls=":", label="常用 z=4 阈值")
    ax1.set_xlabel("token 编辑率（删除/替换/插入，%）")
    ax1.set_ylabel("平均 z 统计量")
    ax1.set_title("KGW 水印强度随编辑率衰减")
    ax1.legend(fontsize=8, ncol=2)
    ax1.grid(alpha=0.3)
    ax2.set_xlabel("token 编辑率（%）")
    ax2.set_ylabel("z≥4 的检出比例")
    ax2.set_title("水印检出功效随编辑率下降（200 次模拟/点）")
    ax2.set_ylim(-0.03, 1.08)
    ax2.legend(title="文本长度")
    ax2.grid(alpha=0.3)
    return _save(fig, "fig05_watermark_decay.png")


def plot_human_fpr(hfpr: pd.DataFrame, cohort: str = "jd_human") -> Optional[Path]:
    if hfpr.empty:
        return None
    # 优先展示 JD 模板化压力集（误报风险最突出），缺失时回退全部人类
    if "cohort" in hfpr.columns and (hfpr["cohort"] == cohort).any():
        hfpr = hfpr[hfpr["cohort"] == cohort]
        cohort_title = "真实招聘 JD 模板化人类文本（误报压力集）"
    else:
        if "cohort" in hfpr.columns:
            hfpr = hfpr[hfpr["cohort"] == "all_human"]
        cohort_title = "全部人类样本"
    fig, ax = plt.subplots(figsize=(9.5, 5))
    detectors = list(hfpr["detector"].unique())
    width = 0.8 / max(len(detectors), 1)
    conds = [c for c in CONDITION_ORDER if c in set(hfpr["condition"])]
    x = np.arange(len(conds))
    for i, det in enumerate(detectors):
        g = hfpr[hfpr["detector"] == det].set_index("condition").reindex(conds)
        ax.bar(x + i * width - 0.4 + width / 2, g["fpr"].fillna(0), width,
               label=detector_label(det))
    ax.set_xticks(x)
    ax.set_xticklabels([condition_label(c) for c in conds], rotation=20, ha="right")
    ax.set_ylabel("人类文本误报率 FPR")
    ax.set_ylim(0, max(0.5, float(hfpr["fpr"].max()) * 1.25))
    ax.set_title(f"确定性扰动对人类文本误报率的影响 —— {cohort_title}")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    return _save(fig, "fig06_human_fpr.png")


def plot_roc(det_df: pd.DataFrame, cohort_fn) -> Optional[Path]:
    orig = det_df[(det_df["condition"] == "original") & det_df["score"].notna()]
    sub = orig[cohort_fn(orig)]
    fig, ax = plt.subplots(figsize=(6.6, 6))
    any_curve = False
    for det, g in sub.groupby("detector"):
        if g["label"].nunique() < 2:
            continue
        y = (g["label"] == "ai").astype(int)
        s = g["score"].astype(float)
        try:
            fpr, tpr, _ = roc_curve(y, s)
            auc = roc_auc_score(y, s)
        except Exception:
            continue
        ax.plot(fpr, tpr, label=f"{detector_label(det)} (AUC={auc:.3f})")
        any_curve = True
    if not any_curve:
        plt.close(fig)
        return None
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax.set_xlabel("假阳性率 FPR")
    ax.set_ylabel("真阳性率 TPR")
    ax.set_title("留出评测集 ROC 曲线")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    return _save(fig, "fig07_roc_curves.png")


def plot_feature_importance(imp: pd.DataFrame, top: int = 15) -> Optional[Path]:
    if imp is None or imp.empty:
        return None
    df = imp.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(df["feature"], df["importance"], color=COLOR_MAIN)
    ax.set_xlabel("随机森林特征重要性")
    ax.set_title(f"风格检测器 Top{top} 重要特征")
    ax.grid(axis="x", alpha=0.3)
    return _save(fig, "fig08_feature_importance.png")
