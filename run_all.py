"""一键复现实验全流程。

用法：
    python run_all.py                # 完整流程（含 LLM 生成/改写/评审，需要 .env Key）
    python run_all.py --skip-llm     # 离线模式：跳过全部在线 LLM 环节
    python run_all.py --skip-hf      # 跳过开源 RoBERTa 检测器
    python run_all.py --tests        # 运行单元测试

步骤：01 语料 -> 02 AI作文 -> 03 变体 -> 04 训练 -> 05 检测
      -> 06 水印 -> 07 分析图表 -> 单元测试
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCRIPTS = ROOT / "scripts"


def run_step(filename: str, argv: list[str] | None = None) -> None:
    cmd = [sys.executable, str(SCRIPTS / filename)] + (argv or [])
    print("\n" + "=" * 78)
    print(f"▶ 运行 {filename} {' '.join(argv or [])}")
    print("=" * 78)
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=ROOT)
    if proc.returncode != 0:
        raise SystemExit(f"步骤 {filename} 失败（exit={proc.returncode}）")
    print(f"✔ {filename} 完成，用时 {time.time() - t0:.1f}s")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-llm", action="store_true", help="跳过 DeepSeek 生成/改写/评审")
    parser.add_argument("--skip-hf", action="store_true", help="跳过 HuggingFace RoBERTa 检测器")
    parser.add_argument("--tests", action="store_true", help="结束后运行全部单元测试")
    args = parser.parse_args()

    t_start = time.time()
    run_step("01_build_corpus.py")
    if not args.skip_llm:
        run_step("02_generate_ai_corpus.py")
        run_step("03_build_variants.py")
    else:
        run_step("03_build_variants.py", ["--no-llm"])
    run_step("04_train_detectors.py")

    det_args = []
    if args.skip_llm:
        det_args.append("--skip-judge")
    if args.skip_hf:
        det_args.append("--skip-hf")
    run_step("05_run_detection.py", det_args)
    run_step("06_watermark_experiment.py")
    run_step("07_analyze_charts.py")

    if args.tests:
        print("\n" + "=" * 78)
        print("▶ 运行单元测试")
        print("=" * 78)
        proc = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"], cwd=ROOT)
        if proc.returncode != 0:
            raise SystemExit("单元测试未全部通过")

    print("\n" + "#" * 78)
    print(f"# 全流程完成，总用时 {(time.time() - t_start)/60:.1f} 分钟")
    print("# 实验表格：outputs/tables/   图表：outputs/figures/")
    print("# 启动工具：python app/server.py  ->  http://127.0.0.1:5000")
    print("#" + "#" * 77)


if __name__ == "__main__":
    main()
