# Third-Party Licenses & Provenance

All original code in **WASI-Code-TTS** (`src/wasi_tts/`, `examples/mini_tasks.jsonl`, `reproduce.py`, `tests/`) is licensed under the [MIT License](LICENSE).

No third-party benchmark datasets or model checkpoints are bundled in this repository. Optional runtime dependencies:

| Dependency | Purpose | License |
|---|---|---|
| `wasi-python` / `wasmtime` | OS-isolated WebAssembly Python execution sandbox | Apache-2.0 / MIT |
| `vllm` / `transformers` | Local GPU multi-sample generation & judging | Apache-2.0 |
| `numpy` / `matplotlib` | Optional publication plot regeneration | BSD / PSF |
