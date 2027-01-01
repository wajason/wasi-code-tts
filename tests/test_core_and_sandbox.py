"""Unit & integration tests for extraction, semantic output matching, voting, judge, and WASI sandbox."""
import importlib.util
import json
import unittest
from pathlib import Path

from wasi_tts.extract import extract_code
from wasi_tts.prompts import build_judge_messages, build_revise_messages, build_synthesis_messages
from wasi_tts.sandbox import TIGHT_LIMITS, execute_many, run_in_wasi
from wasi_tts.voting import group_candidates, outputs_correct, select_with_judge, values_match, vote

ROOT = Path(__file__).resolve().parents[1]


class TestCoreAndSandbox(unittest.TestCase):
    def test_extract_code_with_thinking_and_helpers(self):
        raw = (
            "<think>Let me draft a helper and the main function.</think>\n"
            "```python\ndef _norm(s):\n    return s.lower()\n```\n"
            "```python\ndef is_pal(s):\n    t = _norm(s)\n    return t == t[::-1]\n```"
        )
        code = extract_code(raw, "is_pal", thinking=True)
        self.assertIn("def _norm(s):", code)
        self.assertIn("def is_pal(s):", code)
        # Unfinished thinking without fallback yields empty string
        self.assertEqual(extract_code("<think>still reasoning...", "is_pal", thinking=True, fallback=False), "")

    def test_values_match_numeric_and_strict_bool(self):
        self.assertTrue(values_match(1, 1.0))
        self.assertTrue(values_match(3.1415926535, 3.1415926539, tol=1e-9))
        self.assertFalse(values_match(True, 1))
        self.assertFalse(values_match(False, 0))
        self.assertTrue(values_match([{"a": 1.0}, [True, 2]], [{"a": 1}, [True, 2.0]]))
        self.assertFalse(values_match([1, 2], [2, 1]))

    def test_majority_vote_and_judge_blending(self):
        cands = [
            {"status": "ok", "code": "def f(x): return x+1", "outputs": [2, 3]},
            {"status": "ok", "code": "def f(x): return x+1", "outputs": [2.0, 3.0]},
            {"status": "ok", "code": "def f(x): return x*2", "outputs": [2, 4]},
            {"status": "timeout", "code": "while True: pass"},
        ]
        best, info = vote(cands)
        self.assertTrue(outputs_correct(best, [2, 3]))
        self.assertEqual(info["n_ok"], 3)
        self.assertEqual(info["n_groups"], 2)

        gs = group_candidates(cands, max_groups=4)
        self.assertEqual(len(gs), 2)
        # Judge decisively prefers group 1 (4 votes vs 0) -> flips when w=1.0
        picked = select_with_judge(gs, [0, 4], weight=1.0)
        self.assertEqual(picked, [2, 4])

    def test_prompt_builders_for_synthesis_judge_and_revision(self):
        row = json.loads((ROOT / "examples" / "mini_tasks.jsonl").read_text(encoding="utf-8").splitlines()[0])
        syn = build_synthesis_messages(row, variant="strict")
        self.assertEqual(len(syn), 2)
        self.assertIn("running_sum", syn[1]["content"])

        gs = [
            {"key": "a", "count": 2, "outputs": [[1, 3, 6, 10], [], [-2, 3, 0]], "code": "def running_sum(nums): ..."},
            {"key": "b", "count": 1, "outputs": [[1, 2, 3, 4], [], [-2, 5, -3]], "code": "def running_sum(nums): return nums"},
        ]
        jmsg = build_judge_messages(row, gs, [1, 0])
        self.assertIn("Candidate A:", jmsg[1]["content"])
        self.assertIn("Candidate B:", jmsg[1]["content"])

        rmsg = build_revise_messages(row, gs, [0, 1], errors=[("ZeroDivisionError: div by zero", "1/0")])
        self.assertIn("<-- attempts disagree here", rmsg[1]["content"])

    def test_live_wasi_sandbox_execution_and_isolation(self):
        if importlib.util.find_spec("wasi_python") is None:
            self.skipTest("wasi-python not installed in minimal CPU environment")

        rows = [json.loads(l) for l in (ROOT / "examples" / "mini_tasks.jsonl").read_text(encoding="utf-8").splitlines()]
        r0 = rows[0]
        good = "def running_sum(nums):\n    out, s = [], 0\n    for x in nums:\n        s += x; out.append(s)\n    return out\n"
        inf_loop = "def running_sum(nums):\n    while True: pass\n"
        escape_fs = "def running_sum(nums):\n    return open('/etc/passwd').read()\n"

        res = execute_many(
            [(good, r0["entry_point"], r0["inputs"]),
             (inf_loop, r0["entry_point"], r0["inputs"]),
             (escape_fs, r0["entry_point"], r0["inputs"])],
            workers=1,
            limits=TIGHT_LIMITS,
        )
        self.assertEqual(res[0]["status"], "ok")
        self.assertTrue(outputs_correct(res[0]["outputs"], r0["expected"]))
        self.assertEqual(res[1]["status"], "timeout")
        self.assertEqual(res[2]["status"], "runtime_error")


if __name__ == "__main__":
    unittest.main()
