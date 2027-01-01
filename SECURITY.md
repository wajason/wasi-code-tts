# Security Policy

WASI-Code-TTS relies on `wasi-python` / Wasmtime for OS-level isolation of untrusted LLM code. Never swap `sandbox.py` for raw host `exec()` in multi-tenant environments. Report sandbox escape issues privately via GitHub Security Advisories.
