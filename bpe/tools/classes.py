#!/usr/bin/env python3
"""Writes ../classes.blood: what the pattern of the pre-tokenizer tells apart in Unicode.

It asks the regex engine of the package `tokenizers` about each code point, so the tables are
those of the Unicode version that the engine has (16.0 in 0.22), whatever Python's is.

    pip install tokenizers==0.22.2 && python classes.py
"""

from pathlib import Path

import tokenizers
from tokenizers import Regex
from tokenizers.pre_tokenizers import Split

# All but the surrogates, which a string can't hold.
CODE_POINTS = [*range(0xD800), *range(0xE000, 0x110000)]
# In the order of the constants in words.blood. What is in none of them is class 0.
CLASSES = [
    r"[\p{Lu}\p{Lt}]",
    r"\p{Ll}",
    r"[\p{Lm}\p{Lo}]",
    r"\p{M}",
    r"\p{N}",
    r"[^\S\r\n]",
    r"[\r\n]",
]
PER_LINE = 12


def members(pattern: str) -> set[int]:
    split = Split(Regex(pattern), "removed")
    found = set(CODE_POINTS)
    for start in range(0, len(CODE_POINTS), 4096):
        chunk = CODE_POINTS[start : start + 4096]
        for _, (a, b) in split.pre_tokenize_str("".join(map(chr, chunk))):
            found.difference_update(chunk[a:b])
    return found


def main() -> None:
    of = dict.fromkeys(CODE_POINTS, 0)
    for number, pattern in enumerate(CLASSES, 1):
        for c in members(pattern):
            assert of[c] == 0, f"U+{c:04X} is in two classes"
            of[c] = number
    runs, last = [], None
    for c in CODE_POINTS:
        if of[c] != last:
            last = of[c]
            runs.append(c << 3 | last)
    lines = [", ".join(map(str, runs[i : i + PER_LINE])) for i in range(0, len(runs), PER_LINE)]
    (Path(__file__).resolve().parents[1] / "classes.blood").write_text(
        "namespace bpe\n\n"
        f"// Written by tools/classes.py from tokenizers {tokenizers.__version__}.\n\n"
        "/// The first code point of each run of one class, times 8, plus the class.\n"
        f"const RUNS: [u32; {len(runs)}] = [\n    " + ",\n    ".join(lines) + ",\n]\n"
    )


if __name__ == "__main__":
    main()
