"""Tasks whose truth comes from outside the models: code checked by tests, pictures we drew.

Every task can be graded without trusting any model. Coding tasks run the model's function on
fixed inputs and compare with expected outputs. Vision tasks are drawn here from a seed, so the
right answer is known exactly, and each comes in two views: a PNG for vision-language models and
an ASCII grid for text-only ones. The same question in two views is what lets us measure whether
seeing the picture teaches more bits per dollar than reading it.
"""

from __future__ import annotations

import json
import os
import random
import re
import struct
import subprocess
import sys
import tempfile
import zlib
from dataclasses import dataclass, field
from typing import Any, Literal

View = Literal["text", "image"]

CODE_SPACE = 1 << 16  # assumed answer space for code: caps the bits one coding task can carry


@dataclass(frozen=True)
class Task:
    id: str
    kind: Literal["code", "vision"]
    prompt: str  # text view (or the only view)
    space: int  # size of the answer space, for the prior: log2(space) bits before anyone answers
    answer: str | None = None  # vision: the right answer
    image_prompt: str | None = None  # vision: the question asked alongside the PNG
    png: bytes | None = None
    func: str | None = None  # code: the function name
    tests: list[tuple[list[Any], Any]] = field(default_factory=list)

    def views(self) -> list[View]:
        return ["text", "image"] if self.png is not None else ["text"]


# -- grading -----------------------------------------------------------------------------------


def extract_code(text: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.S)
    return max(blocks, key=len) if blocks else text


def extract_number(text: str) -> str | None:
    m = re.findall(r"-?\d+", text)
    return m[-1] if m else None


HARNESS = """
import json, sys
src = open(sys.argv[1]).read()
cases = json.load(open(sys.argv[2]))
ns = {}
exec(compile(src, "answer.py", "exec"), ns)
f = ns[sys.argv[3]]
out = []
for args in cases:
    try:
        out.append(repr(f(*args)))
    except Exception as e:
        out.append("raise " + type(e).__name__)
print(json.dumps(out))
"""


def _limits() -> None:  # pragma: no cover - runs in the child
    try:
        import resource

        resource.setrlimit(resource.RLIMIT_CPU, (5, 5))
        resource.setrlimit(resource.RLIMIT_AS, (1 << 30, 1 << 30))
    except (ImportError, ValueError, OSError):
        pass


def run_code(code: str, func: str, cases: list[list[Any]], timeout: float = 10.0) -> list[str]:
    """Run model-written code on the inputs in a separate, isolated Python process.

    This is not a sandbox. It limits time and memory and gives the code an empty folder and
    environment, which stops accidents, not attacks. Run live benches in a container or VM.
    """
    with tempfile.TemporaryDirectory() as d:
        paths = [os.path.join(d, n) for n in ("answer.py", "cases.json", "harness.py")]
        for p, body in zip(paths, (code, json.dumps(cases), HARNESS), strict=True):
            with open(p, "w", encoding="utf-8") as f:
                f.write(body)
        try:
            r = subprocess.run(
                [sys.executable, "-I", paths[2], paths[0], paths[1], func],
                capture_output=True,
                text=True,
                timeout=timeout,
                cwd=d,
                env={"PATH": os.environ.get("PATH", "")},
                preexec_fn=_limits if os.name == "posix" else None,
            )
            out = json.loads(r.stdout.strip().splitlines()[-1])
            return [str(o) for o in out]
        except (subprocess.TimeoutExpired, json.JSONDecodeError, IndexError):
            return ["error"] * len(cases)


def grade(task: Task, reply: str) -> tuple[str, bool]:
    """(answer key, correct). Code is keyed by behavior, so programs that act alike vote alike."""
    if task.kind == "code":
        assert task.func is not None
        outs = run_code(extract_code(reply), task.func, [list(a) for a, _ in task.tests])
        want = [repr(e) for _, e in task.tests]
        return "|".join(outs), outs == want
    got = extract_number(reply)
    return (got or "none"), got == task.answer


# -- coding tasks --------------------------------------------------------------------------------

CODE_PROMPT = (
    "Write a Python function `{sig}` that {desc}. Use only the standard library. "
    "Reply with one ```python code block and nothing else."
)

CODING: list[tuple[str, str, str, list[tuple[list[Any], Any]]]] = [
    (
        "roman",
        "roman(n: int) -> str",
        "returns the Roman numeral for 1 <= n <= 3999",
        [([4], "IV"), ([9], "IX"), ([14], "XIV"), ([1994], "MCMXCIV"), ([3999], "MMMCMXCIX")],
    ),
    (
        "rle",
        "rle(s: str) -> str",
        "run-length encodes s as count then char, e.g. 'aaab' -> '3a1b'",
        [(["aaab"], "3a1b"), ([""], ""), (["abc"], "1a1b1c"), (["zzzzzzzzzzzz"], "12z")],
    ),
    (
        "balanced",
        "balanced(s: str) -> bool",
        "says whether the brackets ()[]{} in s are balanced, ignoring other characters",
        [(["([]{})"], True), (["(]"], False), (["a(b)c]"], False), ([""], True), (["(("], False)],
    ),
    (
        "nth_prime",
        "nth_prime(n: int) -> int",
        "returns the n-th prime, with nth_prime(1) == 2",
        [([1], 2), ([2], 3), ([10], 29), ([100], 541), ([1000], 7919)],
    ),
    (
        "merge",
        "merge(iv: list[list[int]]) -> list[list[int]]",
        "merges overlapping closed intervals and returns them sorted by start; touching intervals"
        " such as [1,2] and [2,3] merge",
        [
            ([[[1, 3], [2, 6], [8, 10]]], [[1, 6], [8, 10]]),
            ([[[1, 2], [2, 3]]], [[1, 3]]),
            ([[]], []),
            ([[[5, 7], [1, 2]]], [[1, 2], [5, 7]]),
        ],
    ),
    (
        "edit",
        "edit(a: str, b: str) -> int",
        "returns the Levenshtein distance between a and b",
        [
            (["kitten", "sitting"], 3),
            (["", "abc"], 3),
            (["flaw", "lawn"], 2),
            (["same", "same"], 0),
        ],
    ),
    (
        "to_base",
        "to_base(n: int, b: int) -> str",
        "writes integer n (possibly negative) in base 2 <= b <= 36 with digits 0-9a-z and a leading"
        " '-' for negatives",
        [([255, 16], "ff"), ([-10, 2], "-1010"), ([0, 7], "0"), ([35, 36], "z")],
    ),
    (
        "spiral",
        "spiral(m: list[list[int]]) -> list[int]",
        "returns the elements of matrix m in clockwise spiral order from the top left",
        [
            ([[[1, 2, 3], [4, 5, 6], [7, 8, 9]]], [1, 2, 3, 6, 9, 8, 7, 4, 5]),
            ([[[1, 2], [3, 4], [5, 6]]], [1, 2, 4, 6, 5, 3]),
            ([[]], []),
        ],
    ),
    (
        "weekday",
        "weekday(y: int, m: int, d: int) -> str",
        "returns the English weekday name of the Gregorian date, without importing datetime or"
        " calendar",
        [
            ([2000, 1, 1], "Saturday"),
            ([2024, 2, 29], "Thursday"),
            ([1969, 7, 20], "Sunday"),
            ([2026, 12, 12], "Saturday"),
        ],
    ),
    (
        "islands",
        "islands(g: list[str]) -> int",
        "counts 4-connected groups of '#' in a grid given as equal-length strings",
        [([["#.#", "#..", "..#"]], 3), ([["###", "#.#", "###"]], 1), ([[]], 0)],
    ),
    (
        "topo",
        "topo(n: int, edges: list[list[int]]) -> list[int]",
        "returns the lexicographically smallest topological order of nodes 0..n-1 for directed"
        " edges"
        " [u, v] meaning u before v, or [] if there is a cycle",
        [
            ([4, [[1, 0], [2, 0], [3, 1]]], [2, 3, 1, 0]),
            ([2, [[0, 1], [1, 0]]], []),
            ([3, []], [0, 1, 2]),
        ],
    ),
    (
        "wrap",
        "wrap(text: str, width: int) -> list[str]",
        "greedily wraps words into lines of at most width characters; a longer word gets its"
        " own line",
        [
            (["the quick brown fox", 10], ["the quick", "brown fox"]),
            (["a verylongword b", 4], ["a", "verylongword", "b"]),
            (["", 5], []),
        ],
    ),
    (
        "palin",
        "palin(s: str) -> str",
        "returns the longest palindromic substring of s, the leftmost one on ties",
        [(["babad"], "bab"), (["cbbd"], "bb"), (["a"], "a"), (["abacdfgdcaba"], "aba")],
    ),
    (
        "lis",
        "lis(a: list[int]) -> int",
        "returns the length of the longest strictly increasing subsequence",
        [([[10, 9, 2, 5, 3, 7, 101, 18]], 4), ([[]], 0), ([[7, 7, 7]], 1)],
    ),
    (
        "change",
        "change(coins: list[int], amount: int) -> int",
        "returns the number of ways to make amount from unlimited coins, order not mattering",
        [([[1, 2, 5], 5], 4), ([[2], 3], 0), ([[1], 0], 1), ([[3, 7, 11], 100], 26)],
    ),
    (
        "evalrpn",
        "evalrpn(tokens: list[str]) -> int",
        "evaluates reverse Polish notation with + - * and / where / truncates toward zero",
        [
            ([["2", "1", "+", "3", "*"]], 9),
            ([["4", "13", "5", "/", "+"]], 6),
            ([["7", "-2", "/"]], -3),
        ],
    ),
    (
        "isbn",
        "isbn(s: str) -> bool",
        "says whether s is a valid ISBN-10, ignoring hyphens; 'X' may be the last character only",
        [
            (["0-306-40615-2"], True),
            (["0306406153"], False),
            (["080442957X"], True),
            (["X80442957"], False),
        ],
    ),
    (
        "collatz",
        "collatz(n: int) -> int",
        "returns the number of steps for n to reach 1 under the Collatz map",
        [([1], 0), ([6], 8), ([27], 111)],
    ),
    (
        "anagrams",
        "anagrams(words: list[str]) -> list[list[str]]",
        "groups anagrams; each group keeps input order, and groups are ordered by first appearance",
        [
            (
                [["eat", "tea", "tan", "ate", "nat", "bat"]],
                [["eat", "tea", "ate"], ["tan", "nat"], ["bat"]],
            ),
            ([[]], []),
        ],
    ),
    (
        "sqrt_floor",
        "sqrt_floor(n: int) -> int",
        "returns floor(sqrt(n)) for 0 <= n < 10**40 exactly, without floating point",
        [([0], 0), ([15], 3), ([16], 4), ([10**40 - 1], 10**20 - 1)],
    ),
]


def coding_tasks() -> list[Task]:
    return [
        Task(
            id=f"code/{name}",
            kind="code",
            prompt=CODE_PROMPT.format(sig=sig, desc=desc),
            space=CODE_SPACE,
            func=name,
            tests=tests,
        )
        for name, sig, desc, tests in CODING
    ]


# -- vision tasks ------------------------------------------------------------------------------

COLORS = {"R": (220, 40, 40), "G": (40, 170, 60), "B": (40, 80, 220), ".": (245, 245, 245)}
NAMES = {"R": "red", "G": "green", "B": "blue"}


def png(rgb: list[list[tuple[int, int, int]]]) -> bytes:
    """A minimal PNG writer (8-bit RGB, no filters), so no imaging library is needed."""
    h, w = len(rgb), len(rgb[0])
    raw = b"".join(b"\x00" + bytes(c for px in row for c in px) for row in rgb)

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(raw))
        + (chunk(b"IEND", b""))
    )


def draw(grid: list[str], cell: int = 28, line: int = 2) -> bytes:
    n, m = len(grid), len(grid[0])
    W, H = m * cell + line, n * cell + line
    img = [[(60, 60, 60)] * W for _ in range(H)]
    for r, row in enumerate(grid):
        for c, ch in enumerate(row):
            for y in range(r * cell + line, (r + 1) * cell):
                for x in range(c * cell + line, (c + 1) * cell):
                    img[y][x] = COLORS[ch]
    return png(img)


def vision_tasks(n: int = 20, seed: int = 0) -> list[Task]:
    """Colored grids with counting and comparison questions whose answers are known exactly."""
    rng = random.Random(seed)
    out: list[Task] = []
    for i in range(n):
        size = rng.choice([4, 5, 6, 7, 8])
        fill = rng.uniform(0.3, 0.8)
        grid = [
            "".join(rng.choice("RGB") if rng.random() < fill else "." for _ in range(size))
            for _ in range(size)
        ]
        q = i % 3
        if q == 0:
            col = rng.choice("RGB")
            question = f"How many {NAMES[col]} cells are in the grid?"
            answer = sum(row.count(col) for row in grid)
            space = size * size + 1
        elif q == 1:
            question = "How many cells are colored (not empty)?"
            answer = sum(len(row) - row.count(".") for row in grid)
            space = size * size + 1
        else:
            col = rng.choice("RGB")
            counts = [row.count(col) for row in grid]
            if counts.count(max(counts)) > 1:  # make the answer unique
                r = counts.index(max(counts))
                grid[r] = col + grid[r][1:] if grid[r][0] != col else grid[r]
                counts = [row.count(col) for row in grid]
                if counts.count(max(counts)) > 1:
                    grid[r] = col * size
                    counts = [row.count(col) for row in grid]
            question = f"Which row has the most {NAMES[col]} cells? Count rows from 1 at the top."
            answer = counts.index(max(counts)) + 1
            space = size
        legend = "R = red, G = green, B = blue, . = empty"
        text = (
            f"Here is a {size}x{size} grid ({legend}):\n"
            + "\n".join(" ".join(row) for row in grid)
            + f"\n\n{question} Reply with only the number."
        )
        out.append(
            Task(
                id=f"vision/{i:03d}",
                kind="vision",
                prompt=text,
                image_prompt=(
                    f"The picture shows a {size}x{size} grid of red, green, blue and empty (light"
                    f" grey) cells. {question} Reply with only the number."
                ),
                png=draw(grid),
                space=space,
                answer=str(answer),
            )
        )
    return out
