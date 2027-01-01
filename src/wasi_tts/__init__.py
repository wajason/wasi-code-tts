"""WASI-Code-TTS: WebAssembly-Sandboxed Test-Time Scaling for Local Code-Generation LLMs."""
from wasi_tts.extract import answer_part, extract_code, split_prompt
from wasi_tts.sandbox import DEFAULT_LIMITS, TIGHT_LIMITS, execute_many, run_in_wasi
from wasi_tts.voting import group_candidates, output_key, outputs_correct, select_with_judge, values_match, vote

__version__ = "1.0.0"
__all__ = [
    "DEFAULT_LIMITS",
    "TIGHT_LIMITS",
    "answer_part",
    "execute_many",
    "extract_code",
    "group_candidates",
    "output_key",
    "outputs_correct",
    "run_in_wasi",
    "select_with_judge",
    "split_prompt",
    "values_match",
    "vote",
]
