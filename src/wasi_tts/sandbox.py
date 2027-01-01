"""OS-isolated WebAssembly (WASI / Wasmtime) Python execution sandbox.

Executes untrusted LLM-generated Python functions inside a WASI Python guest with
hard fuel, wall-clock deadline, memory, and stdout caps—zero host filesystem or
network access.
"""
from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from typing import Any

RUNNER = r"""
import ast
import contextlib
import json
import sys

class Quiet:
    def write(self, text):
        return len(text)
    def flush(self):
        pass

def normalize(value):
    if type(value) in (list, tuple):
        return [normalize(item) for item in value]
    if type(value) in (set, frozenset):
        return sorted((normalize(item) for item in value),
                      key=lambda item: json.dumps(item, sort_keys=True))
    if type(value) is dict:
        return {key: normalize(item) for key, item in value.items()}
    return value

def run(payload):
    source, entry, args = payload
    namespace = {"__name__": "__submission__"}
    emit = sys.stdout.write
    dumps = json.dumps
    quiet = Quiet()
    report = {"compile": None, "results": []}
    with contextlib.redirect_stdout(quiet), contextlib.redirect_stderr(quiet):
        try:
            exec(compile(source, "<candidate>", "exec", dont_inherit=True), namespace)
            candidate = namespace[entry]
        except BaseException as exc:
            report["compile"] = type(exc).__name__ + ": " + str(exc)[:300]
            candidate = None
        if candidate is not None:
            for arg in args:
                try:
                    parsed_arg = ast.literal_eval(arg) if isinstance(arg, str) else arg
                    if not isinstance(parsed_arg, tuple):
                        parsed_arg = (parsed_arg,)
                    value = normalize(candidate(*parsed_arg))
                    text = dumps(value, ensure_ascii=True, allow_nan=False)
                    report["results"].append({"ok": text})
                except BaseException as exc:
                    report["results"].append({"err": type(exc).__name__ + ": " + str(exc)[:300]})
    emit(dumps(report, ensure_ascii=True))

run(json.loads(sys.argv[1]))
"""

DEFAULT_LIMITS = dict(
    deadline_s=10.0,
    fuel=5_000_000_000,
    memory_bytes=1024 * 1024 * 1024,
    output_bytes=8 * 1024 * 1024,
)
TIGHT_LIMITS = dict(
    deadline_s=2.0,
    fuel=100_000_000,
    memory_bytes=256 * 1024 * 1024,
    output_bytes=512 * 1024,
)


def run_in_wasi(source: str, entry_point: str, inputs: list[Any], limits: dict | None = None) -> dict:
    """Execute one candidate program over ``inputs`` inside the WASI Python sandbox."""
    if not source or not source.strip():
        return {"status": "no_code"}
    try:
        from wasi_python import run as wasi_run
    except ImportError as exc:
        raise RuntimeError(
            "wasi-python is required for WebAssembly sandboxed execution. "
            "Install it with: pip install wasi-python wasmtime"
        ) from exc

    lim = limits or DEFAULT_LIMITS
    payload = json.dumps([source, entry_point, inputs], ensure_ascii=True)
    try:
        res = wasi_run(["-c", RUNNER, payload], **lim)
    except Exception as exc:
        return {"status": "sandbox_error", "detail": repr(exc)[:300]}

    if res.trapped or res.truncated:
        return {"status": "timeout" if res.trapped else "truncated"}

    out = res.stdout.decode() if isinstance(res.stdout, (bytes, bytearray)) else res.stdout
    try:
        report = json.loads(out)
    except Exception:
        return {"status": "bad_stdout", "exit": res.exit_code, "detail": str(out)[:300]}

    if report["compile"] is not None:
        return {"status": "compile_error", "detail": report["compile"]}
    results = report["results"]
    if len(results) != len(inputs):
        return {"status": "partial", "results": results}
    errs = [r["err"] for r in results if "err" in r]
    if errs:
        return {"status": "runtime_error", "detail": errs[0], "results": results}
    return {"status": "ok", "outputs": [json.loads(r["ok"]) for r in results]}


def _run_job(job: tuple[str, str, list[Any], dict]) -> dict:
    return run_in_wasi(*job)


def execute_many(jobs: list[tuple[str, str, list[Any]]], workers: int = 8, limits: dict | None = None) -> list[dict]:
    """Execute a batch of ``(source, entry_point, inputs)`` jobs across WASI workers."""
    lim = limits or DEFAULT_LIMITS
    full = [(s, e, i, lim) for s, e, i in jobs]
    if workers <= 1 or len(full) <= 1:
        return [_run_job(j) for j in full]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(_run_job, full, chunksize=4))
