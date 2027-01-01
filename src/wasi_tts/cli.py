"""Command-line interface for WASI-Code-TTS (sample, exec, judge, eval)."""
from __future__ import annotations

import argparse
import json
import random
import re
import time
from collections import Counter
from pathlib import Path

from wasi_tts.extract import extract_code
from wasi_tts.prompts import build_judge_messages, build_synthesis_messages
from wasi_tts.sandbox import DEFAULT_LIMITS, TIGHT_LIMITS, execute_many
from wasi_tts.voting import group_candidates, outputs_correct, select_with_judge, vote


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f if line.strip()]


def cmd_exec(args: argparse.Namespace) -> None:
    tasks = {r["task_id"]: r for r in read_jsonl(args.tasks)}
    lines = read_jsonl(args.gen)
    meta = lines[0].get("_meta", {})
    gens = {x["task_id"]: x for x in lines[1:]}
    thinking = bool(meta.get("thinking", args.thinking))
    limits = TIGHT_LIMITS if args.tight else DEFAULT_LIMITS

    jobs, index = [], []
    for tid, g in gens.items():
        row = tasks[tid]
        for j, raw in enumerate(g["raws"]):
            code = extract_code(raw, row["entry_point"], row.get("prompt", ""), thinking=thinking, fallback=args.fallback)
            jobs.append((code, row["entry_point"], row["inputs"]))
            index.append((tid, code))

    res = execute_many(jobs, workers=args.workers, limits=limits)
    out: dict[str, list[dict]] = {}
    for (tid, code), x in zip(index, res):
        cand = {"code": code, **x}
        row = tasks[tid]
        if row.get("expected") is not None:
            cand["correct"] = bool(x["status"] == "ok" and outputs_correct(x["outputs"], row["expected"]))
        out.setdefault(tid, []).append(cand)

    out_path = Path(args.out or args.gen.replace(".jsonl", "") + ".exec.jsonl")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(json.dumps({"_meta": meta}) + "\n")
        for tid in gens:
            f.write(json.dumps({"task_id": tid, "cands": out[tid]}, ensure_ascii=False) + "\n")
    print(out_path, Counter(c["status"] for v in out.values() for c in v))


def cmd_eval(args: argparse.Namespace) -> None:
    tasks = [r for r in read_jsonl(args.tasks) if r.get("expected") is not None]
    runs = [{x["task_id"]: x["cands"] for x in read_jsonl(p) if "task_id" in x} for p in args.exec]
    judge = {x["task_id"]: x for x in read_jsonl(args.judge) if "task_id" in x} if args.judge else {}

    n = len(tasks)
    maj_ok = first_ok = oracle_ok = judged_ok = 0
    for r in tasks:
        cands = [c for run in runs for c in run.get(r["task_id"], [])]
        if not cands:
            continue
        first_ok += bool(cands[0].get("status") == "ok" and outputs_correct(cands[0]["outputs"], r["expected"]))
        oracle_ok += any(c.get("status") == "ok" and outputs_correct(c["outputs"], r["expected"]) for c in cands)
        best, _ = vote(cands)
        m_ok = best is not None and outputs_correct(best, r["expected"])
        maj_ok += m_ok
        j = judge.get(r["task_id"])
        sel = select_with_judge(j["groups"], j["votes"], weight=args.weight) if j else best
        judged_ok += bool(sel is not None and outputs_correct(sel, r["expected"]))

    print(f"Tasks={n} | first={first_ok/n:.4f} | majority={maj_ok/n:.4f} | oracle={oracle_ok/n:.4f}" +
          (f" | judge(w={args.weight})={judged_ok/n:.4f}" if judge else ""))


def cmd_sample(args: argparse.Namespace) -> None:
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    rows = read_jsonl(args.tasks)[: args.limit or None]
    tok = AutoTokenizer.from_pretrained(args.model)
    prompts = [
        tok.apply_chat_template(build_synthesis_messages(r, variant=args.variant), tokenize=False,
                                add_generation_prompt=True, enable_thinking=bool(args.thinking))
        for r in rows
    ]
    llm = LLM(model=args.model, dtype=args.dtype, max_model_len=args.max_model_len,
              gpu_memory_utilization=args.gpu_util, enable_prefix_caching=True, seed=args.seed)
    sp = SamplingParams(n=args.n, temperature=args.temperature, top_p=args.top_p, top_k=args.top_k,
                        max_tokens=args.max_tokens, seed=args.seed)
    t0 = time.time()
    outs = llm.generate(prompts, sp)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(json.dumps({"_meta": vars(args) | {"seconds": round(time.time() - t0, 1)}}) + "\n")
        for r, o in zip(rows, outs):
            f.write(json.dumps({"task_id": r["task_id"], "raws": [c.text for c in o.outputs]}, ensure_ascii=False) + "\n")


def cmd_judge(args: argparse.Namespace) -> None:
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tasks = {r["task_id"]: r for r in read_jsonl(args.tasks)}
    runs = [{x["task_id"]: x["cands"] for x in read_jsonl(p) if "task_id" in x} for p in args.exec]
    tok = AutoTokenizer.from_pretrained(args.model)
    rng = random.Random(args.seed)
    jobs = []
    for tid, row in tasks.items():
        cands = [c for run in runs for c in run.get(tid, [])]
        gs = group_candidates(cands, max_groups=args.max_groups)
        if len(gs) < 2:
            continue
        for _ in range(args.n):
            order = list(range(len(gs)))
            rng.shuffle(order)
            msgs = build_judge_messages(row, gs, order, show_code=True)
            jobs.append((tid, gs, order, tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)))

    llm = LLM(model=args.model, dtype="bfloat16", max_model_len=24576, gpu_memory_utilization=args.gpu_util,
              enable_prefix_caching=True, seed=args.seed)
    sp = SamplingParams(n=1, temperature=args.temperature, top_p=0.95, top_k=20, max_tokens=args.max_tokens, seed=args.seed)
    outs = llm.generate([j[3] for j in jobs], sp) if jobs else []
    res: dict[str, dict] = {}
    for (tid, gs, order, _), o in zip(jobs, outs):
        text = o.outputs[0].text
        ans = text.rsplit("</think>", 1)[1] if "</think>" in text else text
        m = re.findall(r"Answer:\s*\**\s*([A-H])\b", ans)
        e = res.setdefault(tid, {"groups": [{"key": g["key"], "count": g["count"], "outputs": g["outputs"]} for g in gs],
                                 "votes": [0] * len(gs), "invalid": 0})
        if m and "ABCDEFGH".index(m[-1]) < len(order):
            e["votes"][order["ABCDEFGH".index(m[-1])]] += 1
        else:
            e["invalid"] += 1
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(json.dumps({"_meta": vars(args)}) + "\n")
        for tid, e in res.items():
            f.write(json.dumps({"task_id": tid, **e}, ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(prog="wasi-tts", description="WebAssembly-sandboxed test-time scaling for local code LLMs.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_ex = sub.add_parser("exec", help="Execute sampled candidates in WASI sandbox.")
    p_ex.add_argument("--tasks", required=True)
    p_ex.add_argument("--gen", required=True)
    p_ex.add_argument("--out", default="")
    p_ex.add_argument("--workers", type=int, default=8)
    p_ex.add_argument("--thinking", action="store_true")
    p_ex.add_argument("--fallback", action="store_true")
    p_ex.add_argument("--tight", action="store_true", help="Use tight 2s / 1e8 fuel WASI caps.")
    p_ex.set_defaults(fn=cmd_exec)

    p_ev = sub.add_parser("eval", help="Evaluate majority vote and optional disagreement judge.")
    p_ev.add_argument("--tasks", required=True)
    p_ev.add_argument("--exec", nargs="+", required=True)
    p_ev.add_argument("--judge", default="")
    p_ev.add_argument("--weight", type=float, default=1.0)
    p_ev.set_defaults(fn=cmd_eval)

    p_sp = sub.add_parser("sample", help="Sample N candidate programs with vLLM.")
    p_sp.add_argument("--model", required=True)
    p_sp.add_argument("--tasks", required=True)
    p_sp.add_argument("--out", required=True)
    p_sp.add_argument("--variant", default="io", choices=["plain", "io", "strict"])
    p_sp.add_argument("--n", type=int, default=16)
    p_sp.add_argument("--temperature", type=float, default=0.6)
    p_sp.add_argument("--top_p", type=float, default=0.95)
    p_sp.add_argument("--top_k", type=int, default=20)
    p_sp.add_argument("--max_tokens", type=int, default=16384)
    p_sp.add_argument("--thinking", type=int, default=1)
    p_sp.add_argument("--seed", type=int, default=2026)
    p_sp.add_argument("--dtype", default="bfloat16")
    p_sp.add_argument("--max_model_len", type=int, default=20480)
    p_sp.add_argument("--gpu_util", type=float, default=0.85)
    p_sp.add_argument("--limit", type=int, default=0)
    p_sp.set_defaults(fn=cmd_sample)

    p_jg = sub.add_parser("judge", help="Run position-debiased LLM judge ONLY on disagreeing tasks.")
    p_jg.add_argument("--model", required=True)
    p_jg.add_argument("--tasks", required=True)
    p_jg.add_argument("--exec", nargs="+", required=True)
    p_jg.add_argument("--out", required=True)
    p_jg.add_argument("--max_groups", type=int, default=4)
    p_jg.add_argument("--n", type=int, default=4)
    p_jg.add_argument("--temperature", type=float, default=0.6)
    p_jg.add_argument("--max_tokens", type=int, default=12288)
    p_jg.add_argument("--gpu_util", type=float, default=0.85)
    p_jg.add_argument("--seed", type=int, default=2026)
    p_jg.set_defaults(fn=cmd_judge)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
