<div align="center">

# WASI-Code-TTS

**WebAssembly-Sandboxed Execution Voting, Spec-Aware Disagreement Judging & Dispute-Driven Revision for Local Code-Generation LLMs**

[![CI](https://github.com/wajason/wasi-code-tts/actions/workflows/ci.yml/badge.svg)](https://github.com/wajason/wasi-code-tts/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Sandbox: WASI/Wasmtime](https://img.shields.io/badge/Sandbox-WASI%20%2F%20Wasmtime-654FF0)](src/wasi_tts/sandbox.py)
[![Test-Time Scaling](https://img.shields.io/badge/9B%20Local%20LLM-73.6%25%20%E2%86%92%2080.6%25-16A34A)](#empirical-study-129-problem-validation)

[繁體中文](README.zh-TW.md) · [Quickstart](#quickstart) · [Why WASI?](#why-wasi-code-tts) · [Empirical Study](#empirical-study-129-problem-validation) · [Python API & CLI](#python-api--cli) · [Limitations](#limitations--academic-rigor)

</div>

> **Never `exec()` untrusted LLM-generated Python on your host machine. WASI-Code-TTS runs multi-sample local code generation inside an OS-isolated WebAssembly (WASI / Wasmtime) sandbox with hard fuel, wall-clock, and memory ceilings—boosting a frozen local 9B model from 73.64% to 80.62% via execution majority voting + disagreement-only judging.**

<p align="center">
  <img src="docs/media/wasi_sandbox_demo.gif" alt="Live WASI/Wasmtime Sandbox Execution, Attack Isolation, Majority Voting & Disagreement Judge Demo" width="92%"><br>
  <b>Live WASI / Wasmtime Sandbox Execution &amp; Disagreement Arbitration</b><br>
  Traps infinite loop in <code>34.5 ms</code> · blocks <code>open('/etc/passwd')</code> with zero host access · clusters semantic outputs &amp; invokes position-debiased Spec Judge
</p>

---

## Why WASI-Code-TTS?

Teams evaluating or scaling local code-generation models (`≤ 9B`, e.g., `Qwen3.5-9B`, `Qwen2.5-Coder`) face three practical problems:

1. **`exec()` / `subprocess` is a security hazard:** Self-consistency over 16–32 candidate programs means executing thousands of untrusted LLM snippets. Standard Python sandboxes are notoriously escapable, whereas spinning up Docker per snippet is too slow.
2. **Naive string comparison fails on real code outputs:** Equivalent programs return `1` vs. `1.0`, unordered sets, or float residuals at `1e-12`, yet JSON `True` must *never* match integer `1`.
3. **Small-data LoRA SFT can silently hurt:** When teams only have ~100 curated coding tasks, fine-tuning a small coder model often looks great on a tiny dev split while **degrading true cross-validation accuracy**.

```mermaid
flowchart LR
    A["Task Spec + Test Inputs<br/>(Any JSONL / MBPP / HumanEval)"] --> B["Multi-Sample Local LLM<br/>(vLLM Thinking Mode, N=16)"]
    B --> C["WASI / Wasmtime Sandbox<br/>(Hard Fuel · Timeout · RAM Caps<br/>Zero Host FS / Network Access)"]
    C --> D["Canonical Output Clustering<br/>(1e-9 Float Tol · Strict Bool != Int)"]
    D -- "All Agree" --> E["Direct Consensus Output"]
    D -- ">= 2 Distinct Groups" --> F["Position-Debiased Judge / Reviser<br/>(Invoked ONLY on Disagreements)"]
    F --> E
```

---

## Empirical Study (129-Problem Validation)

All experiments follow a pre-registered selection protocol on a 129-problem MBPP-derived Python synthesis validation suite (all-inputs-exact scoring, `1e-9` numeric tolerance, strict JSON boolean typing).

### 1. Test-Time Scaling & Disagreement-Only Judging (`Qwen3.5-9B`)

<p align="center">
  <img src="docs/media/scaling_and_judge.png" alt="Qwen3.5-9B WASI Test-Time Scaling Curve and Judge Weight Sweep" width="96%">
</p>

| System Configuration (`Qwen3.5-9B` / `MiMo-9B`) | Majority / Final Acc | Oracle Pass@N | Key Takeaway |
|---|---:|---:|---|
| `MiMo-V2.6-Distill-Qwen-9B` greedy (no thinking) | 66.67% | 66.67% | Baseline distilled 9B |
| `MiMo-V2.6-Distill-Qwen-9B` thinking `n=8` WASI vote | 72.87% | 80.62% | +6.20 pp purely from WASI execution voting |
| `Qwen3.5-9B` greedy (no thinking) | 73.64% | 73.64% | Strong single-pass baseline |
| `Qwen3.5-9B` thinking `n=8` WASI vote (2 seeds) | 76.74% / 79.84% | 82.95% / 84.50% | ±1.5 pp seed variance at `n=8` |
| `Qwen3.5-9B` thinking `n=16` WASI vote | **79.07%** | **85.27%** | Halves variance; only 2 ties across 129 tasks |
| **`Qwen3.5-9B` `n=16` + Disagreement Judge (`w=1.0`)** | **80.62%** | **85.27%** | **+6.98 pp over greedy**; invokes judge only on disagreements |

- **Zero-regression judging:** Across all weight settings `w ∈ {0.5, 1.0, 2.0}`, combining vote share + judge share (`vote_share + w * judge_share`) with randomized candidate order never broke more than 1 task (`n=8`: **fixed 2, broken 0** at `w=1.0`).
- **WASI limit robustness:** Across **4,800** generated candidates, tightening WASI caps from `10 s / 5e9 fuel` down to `2 s / 1e8 fuel` caused only **2 extra timeouts** and changed **1** majority-voted task.

### 2. The Small-Data LoRA SFT Illusion (`Qwen2.5-Coder-1.5B`)

<p align="center">
  <img src="docs/media/sft_illusion_vs_tts.png" alt="Small-Data LoRA SFT Illusion vs Frozen 9B Test-Time Scaling" width="90%">
</p>

| Method (`Qwen2.5-Coder-1.5B-Instruct`, greedy) | 129-Problem 4-Fold CV | 31-Problem Dev Split | Verdict |
|---|---:|---:|---|
| Zero-shot (`io` prompt) | 58.14% | 51.61% | Honest baseline |
| **3-shot ICL (cross-fold)** | **60.47%** | 48.39% | **Best 1.5B method on 4-fold CV** |
| LoRA SFT (`r=16`, single 103→31 split) | — | *61.29%* | **Illusion:** appears +9.68 pp on tiny dev |
| **LoRA SFT (`r=16`, full 4-fold CV)** | **51.94%** | 45.16% | **Actually drops −6.20 pp vs. zero-shot!** |

> **Practical Takeaway:** Never trust a 30-problem dev split to justify fine-tuning a small coder model on ~100 examples. Cross-fold evaluation exposes severe overfitting, whereas 3-shot ICL or frozen-model WASI test-time scaling delivers reliable gains.

---

## Quickstart

### 1. Offline Clean-Room Verification (CPU-only, < 3 seconds)

```bash
git clone https://github.com/wajason/wasi-code-tts.git && cd wasi-code-tts
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"
PYTHON=.venv/bin/python bash run_cleanroom_check.sh
```

### 2. Run Live WebAssembly Sandbox Execution (Optional `wasi-python`)

```bash
.venv/bin/pip install -e ".[wasi]"
python3 - << 'EOF'
from wasi_tts import run_in_wasi, vote

code_a = "def running_sum(nums):\n    out, s = [], 0\n    for x in nums:\n        s += x; out.append(s)\n    return out\n"
code_bad = "def running_sum(nums):\n    while True: pass\n"
code_escape = "def running_sum(nums):\n    return open('/etc/passwd').read()\n"

inputs = ["([1, 2, 3, 4],)", "([],)"]
cands = [
    run_in_wasi(code_a, "running_sum", inputs),
    run_in_wasi(code_bad, "running_sum", inputs, limits={"deadline_s": 1.0, "fuel": 50_000_000, "memory_bytes": 256*1024*1024, "output_bytes": 65536}),
    run_in_wasi(code_escape, "running_sum", inputs),
]
print([c["status"] for c in cands])       # ['ok', 'timeout', 'runtime_error']
print(vote(cands)[0])                     # [[1, 3, 6, 10], []]
EOF
```

---

## Python API & CLI

Once installed (`pip install -e .`), use the `wasi-tts` CLI on **any** JSONL benchmark (`{task_id, prompt, entry_point, inputs, expected?}` — see [`examples/mini_tasks.jsonl`](examples/mini_tasks.jsonl)):

```bash
# 1. Sample 16 thinking candidates with local vLLM (requires GPU + pip install -e ".[vllm]")
wasi-tts sample --model Qwen/Qwen3.5-9B --tasks examples/mini_tasks.jsonl --n 16 --out runs/gen.jsonl

# 2. Execute all candidates safely in WASI / Wasmtime workers
wasi-tts exec --tasks examples/mini_tasks.jsonl --gen runs/gen.jsonl --workers 16 --thinking

# 3. Invoke position-debiased Judge ONLY on tasks where candidates disagree
wasi-tts judge --model Qwen/Qwen3.5-9B --tasks examples/mini_tasks.jsonl --exec runs/gen.exec.jsonl --out runs/judge.jsonl

# 4. Evaluate exact accuracy (first / majority / oracle / judge-blended)
wasi-tts eval --tasks examples/mini_tasks.jsonl --exec runs/gen.exec.jsonl --judge runs/judge.jsonl --weight 1.0
```

---

## Limitations & Academic Rigor

- **Residual error audit (`n=16`):** Out of 25 remaining errors on the 129-problem validation suite, 19 had all 16 candidates fail—manual inspection revealed **18 of 19** stem from underspecified reference descriptions (unstated constants like `pi=3.1415`, undocumented string formats, or contradictory function names), with only **1** genuine algorithmic failure (`Ludic` sequence) and 6 selection misses.
- **No third-party benchmark datasets bundled:** This repository ships only 3 original synthetic demo tasks (`examples/mini_tasks.jsonl`) and frozen aggregate metrics (`results/study_summary.json`). Download public benchmarks (MBPP, HumanEval) separately from their upstream maintainers.
- **WASI Python stdlib scope:** `wasi-python` supports the Python standard library (and pure-Python/WASI packages) but intentionally blocks host C-extensions, sockets, and filesystem access.

## Citation

```bibtex
@software{wasi_code_tts_2026,
  title  = {WASI-Code-TTS: WebAssembly-Sandboxed Test-Time Scaling for Local Code-Generation LLMs},
  author = {wajason},
  year   = {2026},
  url    = {https://github.com/wajason/wasi-code-tts}
}
```
