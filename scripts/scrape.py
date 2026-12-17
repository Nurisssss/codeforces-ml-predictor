"""Download rated Codeforces problems (metadata, division and tags from the official API,
statements from the problem pages) into a CSV.

Problem pages are behind Cloudflare's bot check, which blocks most cloud servers: run this
on your own computer. scripts/add_metadata.py needs only the API and works anywhere.

Resumable: problems already in the output file are skipped, and progress is saved every
``--save-every`` problems, so an interrupted run can simply be started again.

    python scripts/scrape.py --limit 2000 --out problems.csv
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cfpredict.codeforces import fetch_rated_problems, make_session  # noqa: E402

PROBLEM_URL = "https://codeforces.com/problemset/problem/{contest_id}/{index}"
COLUMNS = ["contestId", "index", "name", "rating", "contestName", "division", "tags", "text"]

log = logging.getLogger("scrape")


def fetch_statement(session: requests.Session, contest_id: int, index: str) -> str | None:
    """Plain text of the problem statement, or None if the page has none."""
    url = PROBLEM_URL.format(contest_id=contest_id, index=index)
    try:
        page = session.get(url, timeout=20)
        page.raise_for_status()
    except requests.RequestException as exc:
        log.warning("failed %s%s: %s", contest_id, index, exc)
        return None
    div = BeautifulSoup(page.content, "html.parser").find("div", class_="problem-statement")
    return div.get_text(separator=" ", strip=True) if div else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("problems.csv"))
    parser.add_argument("--limit", type=int, default=2000, help="number of problems to keep")
    parser.add_argument("--delay", type=float, default=1.5, help="seconds between page requests")
    parser.add_argument("--save-every", type=int, default=50)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    session = make_session()
    problems = fetch_rated_problems(session)[: args.limit]
    log.info("API returned %d rated problems to process", len(problems))

    done: dict[tuple[int, str], str] = {}
    if args.out.exists():
        old = pd.read_csv(args.out).dropna(subset=["text"])
        done = {(int(r.contestId), str(r.index)): r.text for r in old.itertuples()}
        log.info("resuming: %d statements already downloaded", len(done))

    for i, prob in enumerate(problems, 1):
        key = (prob["contestId"], prob["index"])
        if key in done:
            prob["text"] = done[key]
            continue
        prob["text"] = fetch_statement(session, *key)
        log.info("[%d/%d] %s%s", i, len(problems), *key)
        time.sleep(args.delay)
        if i % args.save_every == 0:
            pd.DataFrame(problems[:i], columns=COLUMNS).to_csv(args.out, index=False)

    pd.DataFrame(problems, columns=COLUMNS).to_csv(args.out, index=False)
    log.info("saved %d problems to %s", len(problems), args.out)


if __name__ == "__main__":
    main()
