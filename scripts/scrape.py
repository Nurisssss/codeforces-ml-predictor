"""Download rated Codeforces problems (metadata, division and tags from the official API,
statements from the problem pages) into a CSV.

Problem pages are behind Cloudflare's bot check, which blocks most cloud servers: run this
on your own computer. scripts/add_metadata.py needs only the API and works anywhere.

Resumable: problems already in the output file are skipped, and progress is saved every
``--save-every`` problems, so an interrupted run can simply be started again. If many pages
fail in a row (usually Cloudflare's check), it stops instead of running on for hours.

    python scripts/scrape.py --out problems.csv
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
    parser.add_argument("--limit", type=int, default=20000,
                        help="number of problems to keep (default: all rated problems)")
    parser.add_argument("--delay", type=float, default=1.5, help="seconds between page requests")
    parser.add_argument("--save-every", type=int, default=50)
    parser.add_argument("--max-failures", type=int, default=20,
                        help="stop after this many failed pages in a row")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    session = make_session()
    problems = fetch_rated_problems(session)[: args.limit]
    log.info("API returned %d rated problems to process", len(problems))

    old = pd.DataFrame(columns=COLUMNS)
    if args.out.exists():
        old = pd.read_csv(args.out).dropna(subset=["text"])
        log.info("resuming: %d statements already downloaded", len(old))
    done = {(int(r.contestId), str(r.index)): r.text for r in old.itertuples()}
    for prob in problems:
        prob["text"] = done.get((prob["contestId"], prob["index"]))
    # statements in the file that this run will not visit (beyond --limit, or gone from the
    # API) are kept, so saving never loses work
    wanted = {(p["contestId"], p["index"]) for p in problems}
    keep = old[[key not in wanted for key in done]]

    def save() -> None:
        rows = pd.DataFrame(problems, columns=COLUMNS).dropna(subset=["text"])
        pd.concat([rows, keep[COLUMNS]], ignore_index=True).to_csv(args.out, index=False)

    failures = 0
    for i, prob in enumerate(problems, 1):
        key = (prob["contestId"], prob["index"])
        if prob["text"]:
            continue
        prob["text"] = fetch_statement(session, *key)
        failures = 0 if prob["text"] else failures + 1
        log.info("[%d/%d] %s%s", i, len(problems), *key)
        if failures >= args.max_failures:
            save()
            log.error("%d pages in a row failed, stopping. Codeforces is probably blocking "
                      "these requests (Cloudflare check). Progress is saved: wait a while, "
                      "or try another network, and run the same command again.", failures)
            sys.exit(1)
        time.sleep(args.delay)
        if i % args.save_every == 0:
            save()

    save()
    missing = sum(not p["text"] for p in problems)
    log.info("saved to %s; %d problems still without a statement (run again to retry them)",
             args.out, missing)


if __name__ == "__main__":
    main()
