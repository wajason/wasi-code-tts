"""Semantic output equivalence, execution-based majority voting, and judge blending."""
from __future__ import annotations

import json
import math
from typing import Any


def values_match(pred: Any, gold: Any, tol: float = 1e-9) -> bool:
    """Strict structural & numeric comparison: ordered lists, recursive dicts,
    ``1e-9`` float tolerance, int/float equivalence, and strict JSON ``bool != int``."""
    if isinstance(gold, bool) or isinstance(pred, bool):
        return type(pred) is bool and type(gold) is bool and pred == gold
    if isinstance(gold, (int, float)) and isinstance(pred, (int, float)):
        if pred == gold:
            return True
        return math.isclose(pred, gold, rel_tol=tol, abs_tol=tol)
    if isinstance(gold, list) and isinstance(pred, list):
        return len(pred) == len(gold) and all(values_match(p, g, tol) for p, g in zip(pred, gold))
    if isinstance(gold, dict) and isinstance(pred, dict):
        return set(pred) == set(gold) and all(values_match(pred[k], gold[k], tol) for k in gold)
    return type(pred) is type(gold) and pred == gold


def outputs_correct(pred_outputs: list[Any] | None, gold_outputs: list[Any], tol: float = 1e-9) -> bool:
    """Return True iff every test-case output matches its reference value."""
    if pred_outputs is None or len(pred_outputs) != len(gold_outputs):
        return False
    return all(values_match(p, g, tol=tol) for p, g in zip(pred_outputs, gold_outputs))


def _canon(v: Any) -> Any:
    if isinstance(v, bool) or v is None or isinstance(v, str):
        return v
    if isinstance(v, int):
        return v
    if isinstance(v, float):
        if v.is_integer() and abs(v) < 1e15:
            return int(v)
        return float(f"{v:.9g}")
    if isinstance(v, list):
        return [_canon(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _canon(x) for k, x in v.items()}
    return v


def output_key(outputs: Any) -> str:
    """Canonical JSON key for clustering functionally equivalent execution outputs."""
    return json.dumps(_canon(outputs), sort_keys=True, ensure_ascii=True)


def vote(cands: list[dict], weights: list[float] | None = None) -> tuple[list[Any] | None, dict]:
    """Execution-output majority vote over successful sandboxed candidates.

    Ties break by earliest candidate index so callers can order priority models first.
    """
    groups: dict[str, dict] = {}
    for i, c in enumerate(cands):
        if c.get("status") != "ok":
            continue
        k = output_key(c["outputs"])
        w = 1.0 if weights is None else weights[i]
        g = groups.setdefault(k, {"score": 0.0, "first": i, "outputs": c["outputs"], "members": []})
        g["score"] += w
        g["members"].append(i)
    if not groups:
        return None, {"n_ok": 0, "n_groups": 0, "top_share": 0.0, "members": [], "second_score": 0.0}
    ranked = sorted(groups.values(), key=lambda g: (-g["score"], g["first"]))
    best = ranked[0]
    n_ok = sum(len(g["members"]) for g in groups.values())
    return best["outputs"], {
        "n_ok": n_ok,
        "n_groups": len(groups),
        "top_share": len(best["members"]) / max(1, len(cands)),
        "members": best["members"],
        "second_score": ranked[1]["score"] if len(ranked) > 1 else 0.0,
    }


def group_candidates(cands: list[dict], max_groups: int = 4, rep: str = "shortest") -> list[dict]:
    """Cluster successful candidates by canonical execution output for judging or revision."""
    groups: dict[str, dict] = {}
    for c in cands:
        if c.get("status") != "ok":
            continue
        k = output_key(c["outputs"])
        g = groups.setdefault(k, {"key": k, "count": 0, "outputs": c["outputs"], "codes": []})
        g["count"] += 1
        g["codes"].append(c.get("code", ""))
    gs = sorted(groups.values(), key=lambda g: -g["count"])[:max_groups]
    for g in gs:
        codes = sorted(g["codes"], key=len)
        g["code"] = codes[0] if rep == "shortest" else codes[len(codes) // 2]
        del g["codes"]
    return gs


def select_with_judge(groups: list[dict], judge_votes: list[int], weight: float = 1.0) -> list[Any]:
    """Combine execution majority share with disagreement-judge vote share:
    ``score_i = (count_i / sum(count)) + weight * (judge_i / sum(judge))``.
    """
    tot_c = sum(g["count"] for g in groups) or 1
    tot_j = sum(judge_votes) or 1
    scores = [g["count"] / tot_c + weight * v / tot_j for g, v in zip(groups, judge_votes)]
    best = max(range(len(groups)), key=lambda i: (scores[i], groups[i]["count"]))
    return groups[best]["outputs"]
