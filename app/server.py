"""“去 AI 味”辅助工具 + 教师综合研判看板（Flask 本地应用）。

启动：
    python app/server.py
然后浏览器打开 http://127.0.0.1:5000

设计边界：
- 辅助工具只做本地风格分析与写作质量建议，不做一键规避改写；
- 教师看板只做证据汇总与复核排序，不输出“作弊”自动认定。
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict

from flask import Flask, jsonify, render_template, request, send_from_directory
from flask.json.provider import DefaultJSONProvider

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aitextlab.config import load_config  # noqa: E402
from aitextlab.detectors import RuleDetector, StyloRFDetector, TfidfLRDetector  # noqa: E402
from aitextlab.features import analyze_text  # noqa: E402
from aitextlab.io_utils import read_jsonl  # noqa: E402
from aitextlab.paths import (  # noqa: E402
    DETECTIONS_FILE, FIGURES_DIR, MODELS_DIR, SAMPLES_FILE, TABLES_DIR,
)
from aitextlab.watermark import text_watermark_probe  # noqa: E402
from suggestions import build_suggestions, decision_support  # noqa: E402

app = Flask(__name__, template_folder=str(ROOT / "app" / "templates"),
            static_folder=str(ROOT / "app" / "static"))


def _json_safe(obj: Any) -> Any:
    """递归把 NaN/±Inf 转成 None：浏览器 JSON.parse 不接受非标准 NaN 字面量。"""
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


class SafeJSONProvider(DefaultJSONProvider):
    def dumps(self, obj: Any, **kwargs: Any) -> str:
        return super().dumps(_json_safe(obj), **kwargs)


app.json = SafeJSONProvider(app)
CFG = load_config()

MODELS: Dict[str, Any] = {}
MODEL_ERRORS: Dict[str, str] = {}
for name, cls in (("rule_rubric", RuleDetector), ("tfidf_lr", TfidfLRDetector),
                  ("stylo_rf", StyloRFDetector)):
    try:
        MODELS[name] = cls.load(MODELS_DIR / f"{name}.pkl")
    except Exception as e:  # noqa: BLE001
        MODEL_ERRORS[name] = f"{type(e).__name__}: {e}"


@app.get("/")
def index():
    return render_template("index.html", model_errors=MODEL_ERRORS)


@app.get("/teacher")
def teacher():
    return render_template("teacher.html")


@app.post("/api/analyze")
def api_analyze():
    data = request.get_json(force=True, silent=True) or {}
    text = (data.get("text") or "").strip()
    if len(text) < 20:
        return jsonify({"ok": False, "error": "请输入至少 20 个字符的中文文本再分析。"}), 400

    a = analyze_text(text)
    scores: Dict[str, float] = {"rule_rubric": a.rule_score}
    thresholds: Dict[str, float] = {"rule_rubric": MODELS["rule_rubric"].threshold
                                    if "rule_rubric" in MODELS else 0.5}
    if "tfidf_lr" in MODELS:
        scores["tfidf_lr"] = MODELS["tfidf_lr"].score_text(text)
        thresholds["tfidf_lr"] = MODELS["tfidf_lr"].threshold
    if "stylo_rf" in MODELS:
        scores["stylo_rf"] = MODELS["stylo_rf"].score_text(text)
        thresholds["stylo_rf"] = MODELS["stylo_rf"].threshold

    suggestions = build_suggestions(a)
    support = decision_support(scores, thresholds, a.rule_score)
    probe = text_watermark_probe(text, CFG)

    return jsonify({
        "ok": True,
        "n_chars": len(text),
        "rule_score": round(a.rule_score, 4),
        "rule_reasons": [{"component": k, "score": round(c, 3), "detail": d}
                         for k, c, d in a.rule_reasons],
        "ai_phrase_hits": a.ai_phrase_hits,
        "features": {k: round(v, 4) for k, v in a.features.items()},
        "scores": {k: round(v, 4) for k, v in scores.items()},
        "thresholds": {k: round(v, 4) for k, v in thresholds.items()},
        "suggestions": suggestions,
        "decision_support": support,
        "watermark_probe": probe,
        "ethics_notice": "分析结果仅为统计线索，不能作为作者身份或作弊认定的唯一依据。",
    })


@app.get("/api/dashboard")
def api_dashboard():
    p = TABLES_DIR / "dashboard.json"
    if not p.exists():
        return jsonify({"ok": False, "error": "尚未生成看板数据，请先运行 run_all.py 或步骤 07。"}), 404
    return jsonify({"ok": True, **json.loads(p.read_text(encoding="utf-8"))})


@app.get("/api/samples")
def api_samples():
    samples = read_jsonl(SAMPLES_FILE)
    det_rows = read_jsonl(DETECTIONS_FILE)
    score_map: Dict[tuple, Dict[str, Any]] = {}
    for r in det_rows:
        if r.get("condition") == "original":
            score_map[(r["sample_id"], r["detector"])] = r
    out = []
    for s in samples:
        sid = s["sample_id"]
        scores = {det: row["score"] for (x, det), row in score_map.items() if x == sid}
        out.append({
            "sample_id": sid, "label": s["label"], "source": s["source"],
            "genre": s.get("genre", ""), "split": s.get("split", ""),
            "n_chars": len(s["text"]), "scores": scores,
            "text_preview": s["text"][:120],
        })
    return jsonify({"ok": True, "samples": out})


@app.get("/api/sample/<sample_id>")
def api_sample_detail(sample_id: str):
    samples = {s["sample_id"]: s for s in read_jsonl(SAMPLES_FILE)}
    if sample_id not in samples:
        return jsonify({"ok": False, "error": "样本不存在"}), 404
    s = samples[sample_id]
    det = [r for r in read_jsonl(DETECTIONS_FILE)
           if r["sample_id"] == sample_id and r["condition"] == "original"]
    a = analyze_text(s["text"])
    return jsonify({
        "ok": True,
        "sample": s,
        "detections": det,
        "analysis": {
            "rule_score": round(a.rule_score, 4),
            "ai_phrase_hits": a.ai_phrase_hits,
            "features": {k: round(v, 4) for k, v in a.features.items()},
        },
    })


@app.get("/figures/<path:filename>")
def figures(filename: str):
    return send_from_directory(FIGURES_DIR, filename)


if __name__ == "__main__":
    print("AIText Forensics Lab 本地工具： http://127.0.0.1:5000")
    print("教师综合研判看板：           http://127.0.0.1:5000/teacher")
    app.run(host="127.0.0.1", port=5000, debug=False)
