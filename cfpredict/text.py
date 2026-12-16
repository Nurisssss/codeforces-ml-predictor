"""Parse a raw scraped Codeforces statement into structured parts.

A scraped statement looks like:
    "C. 101 time limit per test 2 seconds memory limit per test 256 megabytes
     input standard input output standard output <legend> Input <...> Output <...>
     Example Input <...> Output <...> Note <...>"
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

HEADER_RE = re.compile(
    r"^\s*(?P<index>[A-Z]\d?)\.\s+(?P<title>.*?)\s+"
    r"time limit per test\s+(?P<time>[\d.]+)\s+seconds?\s+"
    r"memory limit per test\s+(?P<memory>\d+)\s+megabytes\s+"
    r"input\s+(?P<input_src>standard input|\S+)\s+output\s+(?P<output_src>standard output|\S+)\s+",
    re.DOTALL,
)
LATEX_DELIM_RE = re.compile(r"\${3}")
WHITESPACE_RE = re.compile(r"\s+")
# "10^5", "2 \cdot 10^5", "10^{18}"  ->  captures the multiplier and the exponent
POWER_RE = re.compile(r"(?:(\d+)\s*\\cdot\s*)?10\s*\^\s*\{?\s*(\d+)\s*\}?")


@dataclass
class Statement:
    """A statement split into the sections that matter for difficulty."""

    title: str = ""
    index: str = ""
    time_limit_s: float = math.nan  # NaN when the header is missing (pasted body only)
    memory_mb: float = math.nan
    legend: str = ""
    input_spec: str = ""
    output_spec: str = ""
    examples: str = ""
    note: str = ""
    interactive: bool = False
    raw: str = field(default="", repr=False)

    @property
    def body(self) -> str:
        """The text a human reads to understand the task (no examples, no header)."""
        return " ".join(p for p in (self.legend, self.input_spec, self.output_spec, self.note) if p)


def normalize(text: str) -> str:
    """Drop Codeforces' $$$ LaTeX delimiters and collapse whitespace."""
    text = LATEX_DELIM_RE.sub(" ", text)
    return WHITESPACE_RE.sub(" ", text).strip()


def _split_once(text: str, marker: str) -> tuple[str, str]:
    """Split on the first occurrence of ``marker``; the right side is '' if it is absent."""
    pos = text.find(marker)
    if pos == -1:
        return text, ""
    return text[:pos], text[pos + len(marker):]


def parse_statement(raw: str) -> Statement:
    """Parse a raw statement. Never raises: unknown formats end up in ``legend``."""
    raw = raw or ""
    st = Statement(raw=raw)
    rest = raw

    header = HEADER_RE.match(raw)
    if header:
        st.index = header["index"]
        st.title = header["title"].strip()
        st.time_limit_s = float(header["time"])
        st.memory_mb = float(header["memory"])
        rest = raw[header.end():]

    # Sections always come in this order, so each marker is searched for only after the
    # previous one ("Note that ..." inside the legend must not start the Note section).
    interaction = rest.find(" Interaction ")
    input_pos = rest.find(" Input ")
    st.interactive = interaction != -1 and (input_pos == -1 or interaction < rest.find(" Output "))
    st.legend, rest = _split_once(rest, " Input ")
    st.input_spec, rest = _split_once(rest, " Output ")
    for marker in (" Examples ", " Example "):
        if marker in rest:
            st.output_spec, rest = _split_once(rest, marker)
            st.examples, st.note = _split_once(rest, " Note ")
            break
    else:
        st.output_spec, st.note = _split_once(rest, " Note ")

    for name in ("legend", "input_spec", "output_spec", "examples", "note"):
        setattr(st, name, normalize(getattr(st, name)))
    return st


_USER_MATH = [
    (re.compile(r"\$+"), " "),                                       # $n$, $$$n$$$
    (re.compile(r"(\d+)\s*[eE]\s*(\d+)\b"), r"\1 \\cdot 10^{\2}"),   # 2e5
    (re.compile(r"(\d+)\s*[*·⋅×]\s*10\s*\^"), r"\1 \\cdot 10^"),      # 2*10^5, 2·10^5
    (re.compile(r"10\s*\*\*\s*(\d+)"), r"10^{\1}"),                   # 10**5
    (re.compile("≤|<="), r" \\le "),
    (re.compile("≥|>="), r" \\ge "),
]


def normalize_user_text(text: str) -> str:
    """Bring hand-typed math to the form of scraped statements, so the model sees the
    same tokens: "2e5", "2*10^5" and "2·10^5" all become "2 \\cdot 10^{5}"."""
    for pattern, repl in _USER_MATH:
        text = pattern.sub(repl, text)
    return normalize(text)


def count_formulas(text: str) -> int:
    """Formulas written as $...$ (or Codeforces' $$$...$$$)."""
    return text.count("$$$") // 2 if "$$$" in text else text.count("$") // 2


def max_constraint_log10(text: str) -> float:
    """log10 of the largest ``a * 10^b`` bound in the text (e.g. 2*10^5 -> 5.30), 0 if none."""
    best = 0.0
    for mult, exp in POWER_RE.findall(text):
        value = int(exp) + (math.log10(int(mult)) if mult else 0.0)
        best = max(best, value)
    return best
