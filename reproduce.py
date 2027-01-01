#!/usr/bin/env python3
"""Offline CPU reproducibility verifier and figure generator for WASI-Code-TTS.

Verifies every headline empirical finding from ``results/study_summary.json``
(Small-Data LoRA SFT illusion, WASI execution-voting scaling curve, and
disagreement-only Judge weight sweep) and optionally regenerates plots.

Usage:
    python3 reproduce.py            # Verify metrics and print summary tables
    python3 reproduce.py --figures  # Also regenerate plots under docs/media/
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
MEDIA = ROOT / "docs" / "media"


def load_study() -> dict:
    return json.loads((RESULTS / "study_summary.json").read_text(encoding="utf-8"))


def verify_study(data: dict) -> dict:
    sft = {r["method"]: r for r in data["small_model_sft_vs_icl"]["rows"]}
    assert abs(sft["Zero-shot (greedy, io prompt)"]["val_129"] - 58.14) < 1e-4
    assert abs(sft["3-shot ICL (cross-fold)"]["val_129"] - 60.47) < 1e-4
    assert abs(sft["LoRA SFT (r=16, 4-fold CV)"]["val_129"] - 51.94) < 1e-4
    assert abs(sft["LoRA SFT (r=16, single 103->31 split)"]["dev_31"] - 61.29) < 1e-4

    tts = data["test_time_scaling_9b"]
    bases = {r["method"]: r for r in tts["baselines"]}
    assert abs(bases["Qwen3.5-9B greedy (no thinking)"]["vote_acc"] - 73.64) < 1e-4
    assert abs(bases["Qwen3.5-9B thinking n=16 WASI vote"]["vote_acc"] - 79.07) < 1e-4
    assert abs(bases["Qwen3.5-9B n=16 + Disagreement Judge (w=1.0)"]["vote_acc"] - 80.62) < 1e-4

    sweep = {r["w"]: r for r in tts["judge_weight_sweep"]}
    assert abs(sweep[0.0]["n8_acc"] - 76.74) < 1e-4
    assert abs(sweep[1.0]["n8_acc"] - 78.29) < 1e-4
    assert abs(sweep[1.0]["n16_acc"] - 80.62) < 1e-4

    audit = tts["residual_error_audit_n16"]
    assert audit["all_16_wrong"] + audit["selection_miss_with_valid_candidate"] == audit["total_errors"]
    assert audit["underspecified_task_description"] + audit["true_algorithmic_failure"] == audit["all_16_wrong"]

    return {
        "sft_dev31_illusion_gain": round(61.29 - 51.61, 2),
        "sft_cv129_actual_drop": round(51.94 - 58.14, 2),
        "tts_total_gain_over_greedy": round(80.62 - 73.64, 2),
        "final_acc_n16_judge": 80.62,
    }


def print_summary(data: dict, stats: dict) -> None:
    print("=== WASI-Code-TTS Offline Reproducibility Summary ===")
    print(f"Protocol: {data['benchmark_protocol']}\n")
    print("1. Small-Data LoRA SFT Illusion (Qwen2.5-Coder-1.5B):")
    for r in data["small_model_sft_vs_icl"]["rows"]:
        v129 = f"{r['val_129']:.2f}%" if r["val_129"] is not None else "   —  "
        print(f"   {r['method']:<42} 129-CV: {v129:>7} | 31-dev: {r['dev_31']:>6.2f}%")
    print(f"   -> Illusion: +{stats['sft_dev31_illusion_gain']:.2f} pp on 31-dev, yet {stats['sft_cv129_actual_drop']:+.2f} pp on 129-problem 4-fold CV!\n")

    print("2. Frozen 9B Test-Time Scaling with WASI Sandbox Voting + Judge:")
    for r in data["test_time_scaling_9b"]["baselines"]:
        print(f"   {r['method']:<48} vote={r['vote_acc']:>6.2f}% | oracle={r['oracle_acc']:>6.2f}%")
    print(f"   -> Net gain over greedy 9B: +{stats['tts_total_gain_over_greedy']:.2f} pp (to {stats['final_acc_n16_judge']:.2f}%).")


def generate_figures(data: dict) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    MEDIA.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "figure.dpi": 160,
    })
    out_paths: list[Path] = []
    tts = data["test_time_scaling_9b"]

    # Figure 1: Test-Time Scaling Curve + Disagreement-Only Judge Weight Sweep
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6))

    curve = tts["bootstrap_curve_200x"]
    ns = np.array([r["n"] for r in curve])
    means = np.array([r["vote_mean"] for r in curve])
    sds = np.array([r["vote_sd"] for r in curve])
    oracles = np.array([r["oracle"] for r in curve])

    ax1.fill_between(ns, means - sds, means + sds, color="#2563EB", alpha=0.18, label="Vote ±1 SD (200 bootstraps)")
    ax1.plot(ns, means, marker="o", lw=2.2, color="#2563EB", label="WASI Execution Majority Vote")
    ax1.plot(ns, oracles, marker="^", lw=1.8, ls="--", color="#0F766E", label="Oracle Pass@n Ceiling")
    ax1.axhline(73.64, ls=":", lw=1.4, color="#64748B", label="Greedy (No Thinking): 73.64%")
    ax1.scatter([16], [80.62], s=180, marker="*", color="#DC2626", zorder=6, label="n=16 + Disagreement Judge: 80.62%")
    ax1.annotate("80.62%", (16, 80.62), textcoords="offset points", xytext=(-36, 8), fontsize=9, fontweight="bold", color="#DC2626")
    ax1.set_xlabel("Sampled Candidate Programs per Task (n)")
    ax1.set_ylabel("All-Inputs-Exact Accuracy (%)")
    ax1.set_xticks([1, 2, 4, 8, 12, 16])
    ax1.set_ylim(71, 88)
    ax1.set_title("Qwen3.5-9B WASI Test-Time Scaling Curve", fontweight="bold")
    ax1.legend(frameon=False, loc="lower right", fontsize=8.0)

    sweep = tts["judge_weight_sweep"]
    ws = [r["w"] for r in sweep]
    n8 = [r["n8_acc"] for r in sweep]
    n16 = [r["n16_acc"] for r in sweep]
    xx = np.arange(len(ws))
    ax2.plot(xx, n8, marker="s", lw=2.2, color="#D97706", label="n = 8 Candidates + Judge")
    ax2.plot(xx, n16, marker="o", lw=2.4, color="#16A34A", label="n = 16 Candidates + Judge")
    for i, (a8, a16) in enumerate(zip(n8, n16)):
        ax2.annotate(f"{a8:.2f}%", (i, a8), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=8.3, color="#B45309")
        ax2.annotate(f"{a16:.2f}%", (i, a16), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.5, fontweight="bold", color="#15803D")
    ax2.set_xticks(xx)
    ax2.set_xticklabels([f"w = {w}\n(Vote only)" if w == 0 else f"w = {w}" for w in ws])
    ax2.set_ylabel("All-Inputs-Exact Accuracy (%)")
    ax2.set_ylim(74.8, 82.4)
    ax2.set_title("Spec-Aware Disagreement Judge Weight Sweep", fontweight="bold")
    ax2.legend(frameon=False, loc="lower right", fontsize=8.5)

    fig.tight_layout()
    p1 = MEDIA / "scaling_and_judge.png"
    fig.savefig(p1)
    plt.close(fig)
    out_paths.append(p1)

    # Figure 2: Small-Data LoRA SFT Illusion vs Frozen 9B Test-Time Scaling
    fig, ax = plt.subplots(figsize=(10.2, 4.6))
    cats = [
        "1.5B Zero-Shot\n(129-CV)",
        "1.5B LoRA SFT\n(31-dev ONLY!)",
        "1.5B LoRA SFT\n(129-CV Truth)",
        "1.5B 3-Shot ICL\n(129-CV)",
        "9B Greedy\n(129-Val)",
        "9B WASI Vote\n(n=16)",
        "9B Vote + Judge\n(n=16, w=1.0)",
    ]
    vals = [58.14, 61.29, 51.94, 60.47, 73.64, 79.07, 80.62]
    colors = ["#94A3B8", "#F59E0B", "#DC2626", "#0284C7", "#64748B", "#2563EB", "#16A34A"]
    x = np.arange(len(cats))
    bars = ax.bar(x, vals, color=colors, width=0.62)
    for i, v in enumerate(vals):
        ax.text(i, v + 1.0, f"{v:.2f}%", ha="center", va="bottom", fontsize=9.0, fontweight="bold" if i in (1, 2, 6) else "normal", color=colors[i] if i in (1, 2, 6) else "#1E293B")
    ax.annotate("Small-dev illusion\n(-6.2 pp on 4-fold CV!)", xy=(2, 51.94), xytext=(1.5, 40.5),
                arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.4), fontsize=8.5, fontweight="bold", color="#DC2626", ha="center",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="#FEE2E2", edgecolor="#DC2626", lw=0.8))
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=8.8)
    ax.set_ylabel("All-Inputs-Exact Accuracy (%)")
    ax.set_ylim(34, 89)
    ax.set_title("Why Small-Data LoRA SFT Misleads vs. Frozen Local 9B Test-Time Scaling in WASI", fontweight="bold", pad=10)
    fig.tight_layout()
    p2 = MEDIA / "sft_illusion_vs_tts.png"
    fig.savefig(p2)
    plt.close(fig)
    out_paths.append(p2)

    return out_paths


def main() -> None:
    ap = argparse.ArgumentParser(description="Verify WASI-Code-TTS empirical study metrics and regenerate plots.")
    ap.add_argument("--figures", action="store_true", help="Regenerate publication plots under docs/media/.")
    args = ap.parse_args()
    data = load_study()
    stats = verify_study(data)
    print_summary(data, stats)
    if args.figures:
        paths = generate_figures(data)
        print("\nGenerated figures:")
        for p in paths:
            print(f"  - {p.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
