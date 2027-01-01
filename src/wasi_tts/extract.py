"""Thinking-trace-aware Python code extraction from raw LLM completions."""
from __future__ import annotations

import re
import textwrap

SIG_MARK = "Implement this Python function:\n"
FENCED_CODE = re.compile(r"```(?:python|py|python3)?[ \t]*\n(.*?)(?:\n[ \t]*```|\Z)", re.DOTALL | re.IGNORECASE)


def split_prompt(prompt: str) -> tuple[str, str]:
    """Split a task prompt into (natural-language description, function signature)."""
    desc, _, sig = prompt.partition("\n\n" + SIG_MARK)
    if not sig:
        desc, _, sig = prompt.partition(SIG_MARK)
    return desc.strip(), sig.strip()


def answer_part(raw: str) -> str:
    """Return text after a reasoning ``</think>`` closing tag, if present."""
    if "</think>" in raw:
        return raw.rsplit("</think>", 1)[1]
    if "<think>" in raw:  # unfinished reasoning block -> no final answer
        return ""
    return raw


def extract_code(raw: str, entry_point: str, prompt: str = "", thinking: bool = False, fallback: bool = False) -> str:
    """Extract executable Python source defining ``entry_point`` plus any helper blocks.

    When ``thinking=True``, expects the model to close reasoning with ``</think>``;
    unfinished traces return empty unless ``fallback=True``.
    """
    if thinking:
        text = raw.rsplit("</think>", 1)[1] if "</think>" in raw else (raw if fallback else "")
    else:
        text = answer_part(raw)
        if not text.strip() and fallback:
            text = raw.split("<think>", 1)[-1]

    ep = re.escape(entry_point)
    snippets = FENCED_CODE.findall(text) or [text]
    defining = [s for s in snippets if re.search(rf"(?m)^def[ \t]+{ep}\s*\(", textwrap.dedent(s))]
    if defining:
        main = textwrap.dedent(defining[-1]).strip()
        idx = max(i for i, s in enumerate(snippets) if s is defining[-1])
        helpers = []
        for s in snippets[:idx]:
            if s in defining:
                continue
            s2 = textwrap.dedent(s).strip()
            if re.search(r"(?m)^(def |class |import |from )", s2) and not re.search(r"(?m)^(print|assert)\b", s2):
                helpers.append(s2)
        return "\n\n".join(helpers + [main]) + "\n"

    source = textwrap.dedent(snippets[0]).strip()
    if not source:
        return ""
    if not re.search(r"(?m)^def[ \t]+", source) and prompt:
        sig = split_prompt(prompt)[1]
        if sig:
            source = sig + "\n" + textwrap.indent(source, "    ")
    return source + "\n"
