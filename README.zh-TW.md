<div align="center">

# WASI-Code-TTS

**以 WebAssembly（WASI / Wasmtime）安全沙盒驅動之本地程式碼 LLM 測試期擴展、執行投票與分歧評審框架**

[![CI](https://github.com/wajason/wasi-code-tts/actions/workflows/ci.yml/badge.svg)](https://github.com/wajason/wasi-code-tts/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Sandbox: WASI/Wasmtime](https://img.shields.io/badge/Sandbox-WASI%20%2F%20Wasmtime-654FF0)](src/wasi_tts/sandbox.py)
[![Test-Time Scaling](https://img.shields.io/badge/9B%20Local%20LLM-73.6%25%20%E2%86%92%2080.6%25-16A34A)](#實證研究結果129-題驗證集)

[English](README.md) · [快速開始](#快速開始) · [實證研究結果](#實證研究結果129-題驗證集)

</div>

> **絕不在主機直接 `exec()` 不受信任的 LLM 生成程式碼。WASI-Code-TTS 透過 WebAssembly（WASI / Wasmtime）沙盒以硬性燃料（fuel）、時間與記憶體上限隔離執行多組候選程式，搭配語意輸出分群投票與「只看分歧題」的去位置偏誤評審，將凍結的本地 9B 模型從 73.64% 推進至 80.62%。**

<p align="center">
  <img src="docs/media/wasi_sandbox_demo.gif" alt="WASI/Wasmtime 安全沙盒實機攔截、執行投票與分歧評審實況" width="92%"><br>
  <b>實機 WebAssembly（WASI / Wasmtime）沙盒隔離與分歧評審實況</b><br>
  <code>34.5 ms</code> 安全掐斷無窮迴圈 · 阻擋 <code>/etc/passwd</code> 越權讀取 · 語意輸出分群並僅對分歧題呼叫去位置偏誤評審
</p>

---

## 實證研究結果（129 題驗證集）

<p align="center">
  <img src="docs/media/scaling_and_judge.png" alt="Qwen3.5-9B WASI 測試期擴展曲線與評審權重掃描" width="96%">
</p>

<p align="center">
  <img src="docs/media/sft_illusion_vs_tts.png" alt="小資料 LoRA SFT 幻覺與凍結 9B 測試期擴展對照" width="90%">
</p>

- **小資料 LoRA SFT 幻覺（Qwen2.5-Coder-1.5B）**：只看 31 題 dev 會誤以為 SFT 有效（`51.61% → 61.29%`），但在完整 129 題四折交叉驗證上其實**倒退 −6.20 pp**（`58.14% → 51.94%`），表現輸給零訓練成本的 3-shot ICL（`60.47%`）。
- **凍結 9B 測試期擴展（Qwen3.5-9B）**：無思考 greedy `73.64%` → 思考 `n=16` WASI 沙盒執行投票 `79.07%`（Oracle `85.27%`）→ 加入去位置偏誤的分歧評審（`w=1.0`）達 **`80.62%`**（淨提升 `+6.98 pp`，且在全權重掃描中幾乎零退化）。
- **WASI 沙盒安全隔離**：阻擋檔案讀取（如 `/etc/passwd`）與無窮迴圈，且 4,800 份候選在嚴格上限（2 秒／1e8 fuel）下僅多出 2 個逾時。

---

## 快速開始

```bash
git clone https://github.com/wajason/wasi-code-tts.git && cd wasi-code-tts
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"
PYTHON=.venv/bin/python bash run_cleanroom_check.sh
```

完整英文文件、WASI 隔離範例、CLI 用法（`wasi-tts sample / exec / judge / eval`）與錯誤剖析請見 [README.md](README.md)。
