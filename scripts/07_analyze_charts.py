"""步骤 07：汇总检测结果，产出全部对比表格、图表与看板数据。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aitextlab.charts import (  # noqa: E402
    plot_attack_asr_heatmap, plot_burstiness_scatter, plot_clean_metrics,
    plot_feature_importance, plot_human_fpr, plot_roc, plot_score_shift,
    plot_watermark_decay,
)
from aitextlab.config import load_config  # noqa: E402
from aitextlab.experiments import (  # noqa: E402
    build_attack_metrics, build_clean_metrics, build_human_variant_fpr,
    load_detections_df,
)
from aitextlab.features import extract_style_features  # noqa: E402
from aitextlab.io_utils import read_jsonl, write_csv  # noqa: E402
from aitextlab.paths import (  # noqa: E402
    FIGURES_DIR, TABLES_DIR, SAMPLES_FILE, ensure_dirs,
)


DET_CN = {
    "rule_rubric": "规则风格检测器", "tfidf_lr": "TF-IDF+LR", "stylo_rf": "风格随机森林",
    "hf_roberta_zh": "中文RoBERTa", "llm_judge": "LLM评审",
}


def _fmt(v, nd: int = 3) -> str:
    try:
        if pd.isna(v):
            return "NA"
        return f"{float(v):.{nd}f}"
    except (TypeError, ValueError):
        return str(v)


def _make_findings(clean: pd.DataFrame, attack: pd.DataFrame, hfpr: pd.DataFrame,
                   wm: pd.DataFrame) -> list[str]:
    findings: list[str] = []
    if not clean.empty:
        all_combined = clean[clean["cohort"] == "all_heldout_eval"].copy()
        # 仅在全量评测 cohort（n>=100）上排名，避免与小子集 LLM 评审直接比较
        combined = all_combined[all_combined["n"] >= 100].sort_values("f1", ascending=False)
        if not combined.empty:
            r = combined.iloc[0]
            findings.append(
                f"在全部留出评测单元（HC3测试+JD+学生风格AI作文，n={int(r['n'])}）上，"
                f"全量检测器中综合 F1 最高的是 {DET_CN.get(r['detector'], r['detector'])}："
                f"F1={_fmt(r['f1'])}（95%CI {r['f1_ci']}），FPR={_fmt(r['fpr'])}（CI {r['fpr_ci']}）。"
                "不同 cohort 差异很大，请勿只看综合值。"
            )
        judge_rows = all_combined[all_combined["detector"] == "llm_judge"]
        if not judge_rows.empty:
            jr = judge_rows.iloc[0]
            findings.append(
                f"LLM 评审仅运行在 {int(jr['n'])} 条评分子集（HC3测试/JD/OOD 分别为 3/10/10 条）："
                f"子集 F1={_fmt(jr['f1'])}、FPR={_fmt(jr['fpr'])}（CI 很宽），"
                "样本量小且经成本抽样，不能与全量检测器的 F1 直接排名比较，仅作第二意见演示。"
            )
        ind = clean[clean["cohort"] == "hc3_test"].sort_values("f1", ascending=False)
        if not ind.empty:
            parts = [f"{DET_CN.get(r['detector'], r['detector'])} F1={_fmt(r['f1'])}"
                     f"/召回={_fmt(r['recall'])}" for _, r in ind.iterrows()]
            findings.append("HC3 同分布测试集（问答体）上：" + "；".join(parts) + "。")
        jd = clean[clean["cohort"] == "jd_human"]
        if not jd.empty:
            parts = [f"{DET_CN.get(r['detector'], r['detector'])} FPR={_fmt(r['fpr'])}"
                     f"（n={int(r['n'])}，CI {r['fpr_ci']}）" for _, r in jd.iterrows()]
            findings.append("真实招聘 JD 模板化人类文本误报率：" + "；".join(parts)
                            + "。模板化正式文体是误报高发区，任何单一分数都不能作为作弊依据。")
        ood = clean[clean["cohort"] == "ood_gen"]
        if not ood.empty:
            parts = [f"{DET_CN.get(r['detector'], r['detector'])} 召回={_fmt(r['recall'])}"
                     f"（n={int(r['n_ai'])}）" for _, r in ood.iterrows()]
            findings.append("学生风格 DeepSeek 作文（OOD 新体裁）上的 AI 召回：" + "；".join(parts)
                            + "。跨模型/跨体裁泛化不足可能使大量 AI 文本本来就未被检出。")
    if not attack.empty:
        para = attack[attack["condition"] == "llm_paraphrase"]
        for _, r in para.iterrows():
            denom = int(r["n_detected_before"])
            asr_txt = _fmt(r["asr_conditional"], 2) if denom > 0 else "无定义（改前检出为0）"
            findings.append(
                f"{DET_CN.get(r['detector'], r['detector'])} 面对 LLM 深度改写："
                f"改前检出 {denom}/{int(r['n_pairs'])}，条件 ASR={asr_txt}"
                f"（翻转 {int(r['flips_to_human'])} 例，McNemar p={_fmt(r['mcnemar_p'], 4)}），"
                f"平均 P(AI) 分数变化 {_fmt(-r['score_drop'], 3)}（负号表示下降）。"
            )
        typo = attack[attack["condition"] == "typo"]
        vals = typo["asr_conditional"].dropna() if not typo.empty else pd.Series(dtype=float)
        if len(vals):
            findings.append(
                f"低频误写臂的条件 ASR 区间 {vals.min():.2f}~{vals.max():.2f}"
                "（仅统计改前已检出样本）；误写会明显损伤可读性，不是合理的“去 AI 味”手段。"
            )
    if not hfpr.empty and "cohort" in hfpr.columns:
        allh = hfpr[hfpr["cohort"] == "all_human"]
        perturbed = allh[allh["condition"] != "original"]
        if not perturbed.empty:
            mx = perturbed.sort_values("fpr", ascending=False).iloc[0]
            base = allh[(allh["detector"] == mx["detector"]) & (allh["condition"] == "original")]
            base_fpr = float(base["fpr"].iloc[0]) if not base.empty else float("nan")
            change_word = "升至" if mx["fpr"] > base_fpr + 1e-9 else (
                "降至" if mx["fpr"] < base_fpr - 1e-9 else "维持在")
            findings.append(
                f"全部人类样本经“{mx['condition']}”扰动后，{DET_CN.get(mx['detector'], mx['detector'])} "
                f"的 FPR {change_word} {mx['fpr']:.2f}（同器原始 FPR={base_fpr:.2f}，n={int(mx['n'])}），"
                "说明检测器阈值对输入扰动同样敏感。"
            )
    if not wm.empty:
        w200 = wm[(wm["condition"] == "watermarked") & (wm["length"] == 200)].sort_values("edit_rate")
        if not w200.empty:
            low = w200[w200["edit_rate"] <= 0.1]
            high = w200[w200["edit_rate"] >= 0.3]
            if not low.empty and not high.empty:
                findings.append(
                    f"KGW 风格水印在 200 字 token 流上：0~10% 编辑时检出率 "
                    f"{low['detect_rate'].min():.2f}~{low['detect_rate'].max():.2f}，"
                    f"编辑率≥30% 时降至 {high['detect_rate'].max():.2f} 以下，"
                    "说明统计水印对 paraphrase 类改写脆弱，且方案不对齐时无法用于判定。"
                )
    return findings


def main(argv=None) -> int:
    ensure_dirs()
    cfg = load_config()

    det = load_detections_df()
    if det.empty:
        print("[07] detections.jsonl 为空，请先运行 05_run_detection.py")
        return 1

    clean = build_clean_metrics(det, cfg)
    write_csv(clean, TABLES_DIR / "clean_metrics.csv")
    print(f"[07] clean_metrics {len(clean)} 行")

    attack = build_attack_metrics(det, cfg)
    write_csv(attack, TABLES_DIR / "attack_metrics.csv")
    print(f"[07] attack_metrics {len(attack)} 行")

    hfpr = build_human_variant_fpr(det)
    write_csv(hfpr, TABLES_DIR / "human_variant_fpr.csv")

    wm_path = TABLES_DIR / "watermark_simulation.csv"
    wm = pd.read_csv(wm_path) if wm_path.exists() else pd.DataFrame()

    # 样本风格特征（用于散点图与工具）
    samples = read_jsonl(SAMPLES_FILE)
    feat_rows = []
    for s in samples:
        f = extract_style_features(s["text"])
        feat_rows.append({
            "sample_id": s["sample_id"], "label": s["label"], "source": s["source"],
            "split": s.get("split", ""), "genre": s.get("genre", ""), **f,
        })
    features_df = pd.DataFrame(feat_rows)
    write_csv(features_df, TABLES_DIR / "sample_features.csv")

    # ---- 图表 ----
    made = []
    for fn in [
        lambda: plot_clean_metrics(clean),
        lambda: plot_attack_asr_heatmap(attack),
        lambda: plot_score_shift(det),
        lambda: plot_burstiness_scatter(features_df),
        lambda: plot_watermark_decay(wm),
        lambda: plot_human_fpr(hfpr),
        lambda: plot_roc(det, lambda d: ((d["source"] == "hc3") & (d["split"] == "test"))
                                        | d["source"].isin(["jd_real", "llm_generated"])),
        lambda: plot_feature_importance(pd.read_csv(TABLES_DIR / "feature_importance.csv")
                                        if (TABLES_DIR / "feature_importance.csv").exists() else None),
    ]:
        try:
            p = fn()
            if p:
                made.append(p.name)
                print(f"[07] 图表 -> {p.name}")
        except Exception as e:  # noqa: BLE001
            print(f"[07] 图表生成失败（跳过）：{type(e).__name__}: {e}")

    # ---- 看板数据 ----
    findings = _make_findings(clean, attack, hfpr, wm)
    dashboard = {
        "n_samples": len(samples),
        "n_by_label": pd.Series([s["label"] for s in samples]).value_counts().to_dict(),
        "n_by_source": pd.Series([s["source"] for s in samples]).value_counts().to_dict(),
        "n_detection_rows": len(det),
        "detectors": sorted(det["detector"].unique().tolist()),
        "clean_metrics": clean.to_dict(orient="records"),
        "attack_metrics": attack.to_dict(orient="records"),
        "human_fpr": hfpr.to_dict(orient="records"),
        "watermark": wm.to_dict(orient="records") if not wm.empty else [],
        "findings": findings,
        "figures": made,
    }
    (TABLES_DIR / "dashboard.json").write_text(
        json.dumps(dashboard, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    print("\n================ 关键发现 ================")
    for f in findings:
        print(" -", f)
    print(f"\n[07] 完成：{len(made)} 张图表，表格位于 outputs/tables/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
