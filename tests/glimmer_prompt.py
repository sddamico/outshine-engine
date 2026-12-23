"""Render the same low-effort token IDs for native and short llama.cpp comparisons."""
from pathlib import Path

from jinja2 import Environment
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1] / "models/Muse-Glimmer-1.5-30B-NVFP4"
_TOKENIZER = Tokenizer.from_file(str(ROOT / "tokenizer.json"))
_TEMPLATE = Environment(trim_blocks=True, lstrip_blocks=True).from_string(
    (ROOT / "chat_template.jinja").read_text().replace("{%- generation %}", "").replace("{%- endgeneration %}", ""))


def prompt_ids(messages):
    prompt = _TEMPLATE.render(messages=messages, tools=None, reasoning_effort="low",
                              add_generation_prompt=True, bos_token="<|begin_of_text|>", current_date=None)
    return _TOKENIZER.encode(prompt, add_special_tokens=False).ids
