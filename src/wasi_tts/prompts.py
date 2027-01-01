"""Prompt builders for code synthesis, randomized-order judging, and dispute revision."""
from __future__ import annotations

import ast
import json

from wasi_tts.extract import split_prompt
from wasi_tts.voting import output_key

IO_SYSTEM = (
    "You are an expert Python programmer. Write a correct, self-contained solution.\n"
    "Rules:\n"
    "- Define the function with exactly the given name and parameters.\n"
    "- Use only the Python standard library.\n"
    "- Return the result; do not print it and do not read input.\n"
    "- Follow every requirement in the task literally, including the exact return type, "
    "ordering, string format and edge cases it mentions.\n"
    "- Do not include tests, examples or explanations.\n"
    "Reply with a single ```python code block."
)

STRICT_SPEC_SYSTEM = (
    "You are an expert Python programmer. Write a correct, self-contained solution.\n"
    "Rules:\n"
    "- Define the function with exactly the given name and parameters.\n"
    "- Use only the Python standard library.\n"
    "- Return the result; do not print it and do not read input.\n"
    "- Read the task statement as a precise specification: exact return type, ordering, "
    "tie-breaking, string format, constants, rounding, inclusive/exclusive bounds, and edge cases.\n"
    "- Before answering, trace your function on the given calls and verify consistency.\n"
    "- Do not include tests, examples or explanations.\n"
    "Reply with a single ```python code block."
)

JUDGE_SYSTEM = (
    "You are a meticulous Python reviewer. Several candidate implementations of the same task "
    "behave differently on the given calls. First work out, from the task description alone, "
    "what each call should return. Then compare every candidate's return values with yours. "
    "Check return types, ordering, exact strings, rounding, tie-breaking, and edge cases. "
    "Finish with a line of the form 'Answer: X' where X is the letter of the best candidate."
)

REVISE_NOTE = (
    "\n\nYou are reviewing a task where earlier attempts disagree. Read the task description "
    "word by word, determine what each call must return, and write one complete implementation "
    "in a single ```python code block."
)


def render_calls(entry_point: str, inputs: list, max_chars: int = 400, max_calls: int = 6) -> list[str]:
    lines = []
    for raw in inputs[:max_calls]:
        try:
            args = ast.literal_eval(raw) if isinstance(raw, str) else raw
            if not isinstance(args, tuple):
                args = (args,)
            call = f"{entry_point}({', '.join(repr(a) for a in args)})"
        except Exception:
            call = f"{entry_point}(*{raw})"
        if len(call) > max_chars:
            call = call[: max_chars - 5] + " ...)"
        lines.append(call)
    return lines


def build_synthesis_messages(row: dict, variant: str = "io", shots: list[dict] | None = None) -> list[dict]:
    """Build chat messages for code generation with optional call examples and few-shot turns."""
    system = STRICT_SPEC_SYSTEM if variant == "strict" else IO_SYSTEM

    def _user_msg(item: dict) -> str:
        desc, sig = split_prompt(item["prompt"])
        msg = f"{desc}\n\nFunction signature:\n```python\n{sig}\n```"
        if variant in ("io", "strict") and item.get("inputs"):
            calls = "\n".join(render_calls(item["entry_point"], item["inputs"]))
            msg += f"\n\nThe function will be called with these arguments:\n```python\n{calls}\n```"
        return msg

    msgs = [{"role": "system", "content": system}]
    for ex in shots or []:
        msgs.append({"role": "user", "content": _user_msg(ex)})
        msgs.append({"role": "assistant", "content": "```python\n" + ex["code"].strip() + "\n```"})
    msgs.append({"role": "user", "content": _user_msg(row)})
    return msgs


def build_judge_messages(row: dict, groups: list[dict], order: list[int], show_code: bool = True) -> list[dict]:
    """Build a position-debiased judge prompt comparing distinct candidate behaviours."""
    desc, sig = split_prompt(row["prompt"])
    calls = render_calls(row["entry_point"], row["inputs"])
    parts = [f"Task:\n{desc}\n\nFunction signature:\n```python\n{sig}\n```"]
    for letter, gi in zip("ABCDEFGH", order):
        g = groups[gi]
        lines = (
            [f"Candidate {letter}:", "```python", g["code"].strip(), "```", "Return values (JSON):"]
            if show_code
            else [f"Candidate {letter} return values (JSON):"]
        )
        for call, val in zip(calls, g["outputs"]):
            s = json.dumps(val, ensure_ascii=False)
            lines.append(f"- {call} -> {s if len(s) <= 300 else s[:300] + ' ...'}")
        parts.append("\n".join(lines))
    parts.append("Which candidate returns exactly the values the task description requires? End with 'Answer: <letter>'.")
    return [{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": "\n\n".join(parts)}]


def build_revise_messages(row: dict, groups: list[dict], order: list[int], errors: list[tuple[str, str]] | None = None) -> list[dict]:
    """Build a dispute-aware revision prompt highlighting exact calls where attempts disagree."""
    desc, sig = split_prompt(row["prompt"])
    calls = render_calls(row["entry_point"], row["inputs"])
    differ = (
        [i for i in range(len(calls)) if len({output_key([g["outputs"][i]]) for g in groups}) > 1]
        if len(groups) > 1
        else []
    )
    parts = [
        f"Task:\n{desc}\n\nFunction signature:\n```python\n{sig}\n```",
        "Calls:\n```python\n" + "\n".join(calls) + "\n```",
    ]
    for letter, gi in zip("ABCD", order):
        g = groups[gi]
        lines = [f"Attempt {letter}:", "```python", g["code"].strip(), "```", "Return values:"]
        for i, call in enumerate(calls):
            v = g["outputs"][i]
            mark = f"  [{type(v).__name__}]  <-- attempts disagree here" if i in differ else ""
            s = json.dumps(v, ensure_ascii=False)
            lines.append(f"- {call} -> {s if len(s) <= 240 else s[:240] + ' ...'}{mark}")
        parts.append("\n".join(lines))
    for detail, code in errors or []:
        parts.append(f"Another attempt crashed with `{detail[:200]}`:\n```python\n{code.strip()[:1200]}\n```")
    parts.append("Decide what each call must return according to the description, then write the final implementation.")
    return [{"role": "system", "content": IO_SYSTEM + REVISE_NOTE}, {"role": "user", "content": "\n\n".join(parts)}]
