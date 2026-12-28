#!/usr/bin/env python3
"""Writes ../testdata/crate_ids.json: texts, and what the package `tokenizers` makes of them.

pip install tokenizers==0.22.2 && python crate_ids.py TOKENIZER.json
"""

import json
import random
import sys
from pathlib import Path

from tokenizers import Tokenizer

# Each ends or starts a match of the pattern somewhere, or looks as if it did.
JOINTS = [
    "'s",
    "'S",
    "'ſ",
    "'re",
    "'RE",
    "'ve",
    "'lL",
    "'d",
    "'m",
    "'",
    "'é",
    "a",
    "A",
    "é",
    "É",
    "ǅ",
    "ʰ",
    "中",
    "\u0301",
    "\u0903",
    "1",
    "²",
    "Ⅷ",
    "٣",
    "!",
    "_",
    "/",
    "😀",
    "👩‍👩‍👧",
    "🇫🇷",
    "\u200d",
    "\ufe0f",
    "\u0378",
    "\U0010ffff",
    " ",
    "  ",
    "\t",
    "\n",
    "\r",
    "\r\n",
    "\u00a0",
    "\u3000",
    "\u2028",
    "\x0b",
    "\x85",
    "\x00",
    "<|",
    "|>",
    "<|eot|>",
    "<|start|>",
    "<|start|",
    "<|reserved_special_token_7|>",
    "<|reserved_special_token_77|>",
]
PLAIN = [
    "",
    "Hello, world! It's 12345678 o'clock, they'll say; we'Ve been there.",
    'fn main() {\n    println!("{}", a[i] /= 2);\n\n\n}\n\r\n\t\t// end//\n/',
    "Zażółć gęślą jaźń. Съешь же ещё этих мягких французских булок. 敏捷的棕色狐狸跳过了懒狗。",
    "सभी मनुष्यों को गौरव और अधिकारों के मामले में जन्मजात स्वतन्त्रता और समानता प्राप्त है। السلام عليكم",
    "HTTPServerERROR XMLHttpRequest iPhone McDonald's e\u0301COLE \u0301ABC \u0301Abc ʰABC 中ABC中 ABC中",
    " " * 200 + "x" + "\n" * 90 + "=" * 300 + "\r\n" * 40 + "/" * 70,
    "abcdefghij" * 30 + "ACGT" * 100,
]  # fmt: skip


def main() -> None:
    tokenizer = Tokenizer.from_file(sys.argv[1])
    draw = random.Random(0)
    words = ["".join(draw.choices("etaoinshrdlucmf", k=n)) for n in (*range(1, 70), 200, 1000)]
    mixed = ["".join(draw.choices(JOINTS, k=draw.choice((3, 8, 60)))) for _ in range(200)]
    encoded = [
        {"text": t, "ids": tokenizer.encode(t, add_special_tokens=False).ids}
        for t in PLAIN + words + mixed
    ]
    # Bytes that aren't UTF-8 are more likely between the rare tokens.
    size = tokenizer.get_vocab_size()
    drawn = [
        [draw.choice((draw.randrange(300), draw.randrange(size + 9))) for _ in range(30)]
        for _ in range(60)
    ]
    decoded = [
        {"ids": ids, "text": tokenizer.decode(ids, skip_special_tokens=False)} for ids in drawn
    ]
    out = Path(__file__).resolve().parents[1] / "testdata" / "crate_ids.json"
    out.write_text(
        json.dumps(
            {"encoded": encoded, "decoded": decoded}, ensure_ascii=False, separators=(",", ":")
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
