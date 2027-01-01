# Contributing to WASI-Code-TTS

Contributions are welcome — including adapters for HumanEval/LiveCodeBench/SWE-bench-lite, OpenAI-compatible HTTP sampling backends (Ollama/llama.cpp/SGLang), and new consensus estimators.

1. Fork and create a feature branch.
2. Install with `pip install -e ".[dev,wasi]"`.
3. Run `bash run_cleanroom_check.sh` and confirm all tests (including live WASI isolation & hygiene checks) pass.
