"""Codeforces API client and contest classification.

Only the official JSON API is used here (https://codeforces.com/apiHelp). Problem pages
are a separate concern (see scripts/scrape.py).
"""

from __future__ import annotations

import re

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

API = "https://codeforces.com/api/"

# Order matters: the first matching rule wins.
DIVISION_RULES: list[tuple[str, re.Pattern]] = [
    ("icpc", re.compile(r"icpc|championship|olympiad|helvetic|team|mirror", re.I)),
    ("div1+2", re.compile(r"div\.?\s*1\s*\+\s*div\.?\s*2|global round|good bye|^hello", re.I)),
    ("educational", re.compile(r"educational", re.I)),
    ("div4", re.compile(r"div\.?\s*4\b", re.I)),
    ("div3", re.compile(r"div\.?\s*3\b", re.I)),
    ("div2", re.compile(r"div\.?\s*2\b", re.I)),
    ("div1", re.compile(r"div\.?\s*1\b", re.I)),
]
DIVISIONS = ["div1", "div1+2", "div2", "educational", "div3", "div4", "icpc", "other"]

# The official Codeforces tags (without "*special"), as returned by the API.
TAGS = [
    "2-sat", "binary search", "bitmasks", "brute force", "chinese remainder theorem",
    "combinatorics", "communication", "constructive algorithms", "data structures",
    "dfs and similar", "divide and conquer", "dp", "dsu", "expression parsing", "fft",
    "flows", "games", "geometry", "graph matchings", "graphs", "greedy", "hashing",
    "implementation", "interactive", "math", "matrices", "meet-in-the-middle",
    "number theory", "probabilities", "schedules", "shortest paths", "sortings",
    "string suffix structures", "strings", "ternary search", "trees", "two pointers",
]


def division_from_name(contest_name: str) -> str:
    """'Codeforces Round 1142 (Div. 1)' -> 'div1'. Unknown formats -> 'other'."""
    for division, pattern in DIVISION_RULES:
        if pattern.search(contest_name or ""):
            return division
    return "other"


def make_session() -> requests.Session:
    """HTTP session that retries on 429 / 5xx with exponential backoff."""
    session = requests.Session()
    retry = Retry(total=5, backoff_factor=2, status_forcelist=(429, 500, 502, 503, 504))
    session.mount("https://", HTTPAdapter(max_retries=retry))
    session.headers["User-Agent"] = "cf-difficulty-research/0.3 (educational project)"
    return session


def _call(session: requests.Session, method: str, **params) -> dict | list:
    payload = session.get(API + method, params=params, timeout=60).json()
    if payload.get("status") != "OK":
        raise RuntimeError(f"Codeforces API error in {method}: {payload.get('comment')}")
    return payload["result"]


def fetch_contest_names(session: requests.Session) -> dict[int, str]:
    return {c["id"]: c["name"] for c in _call(session, "contest.list", gym="false")}


def fetch_rated_problems(session: requests.Session) -> list[dict]:
    """All rated problems with tags, contest name and division (no statements)."""
    names = fetch_contest_names(session)
    problems = []
    for p in _call(session, "problemset.problems")["problems"]:
        if "rating" not in p or "contestId" not in p:
            continue
        name = names.get(p["contestId"], "")
        problems.append({
            "contestId": p["contestId"],
            "index": p["index"],
            "name": p["name"],
            "rating": p["rating"],
            "tags": ";".join(t for t in p.get("tags", []) if not t.startswith("*")),
            "contestName": name,
            "division": division_from_name(name),
        })
    return problems
