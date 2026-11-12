"""
Measure English-discourse density for each word in data/words.csv.

For each word and its English anchor:
  1. Query English Wikipedia REST API for 2024 pageview total
     (falls back to 0 if no article found)
  2. Query wordfreq for English frequency (Zipf scale)

Output: results/discourse_density.csv
  word, lang, category, anchor,
  wiki_views_30d, en_zipf,
  anchor_wiki_views_30d, anchor_en_zipf

Run:
    python src/discourse_density.py [--dry-run]

Rate-limits: ~1 request/second (Wikimedia policy).
"""

import argparse
import csv
import time
from pathlib import Path

import requests
import wordfreq

ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = ROOT / "data" / "words.csv"
OUT_FILE = ROOT / "results" / "discourse_density.csv"

WIKI_API = (
    "https://en.wikipedia.org/api/rest_v1/metrics/pageviews/per-article"
    "/en.wikipedia/all-access/all-agents/{title}/monthly/20240101/20241231"
)
HEADERS = {"User-Agent": "lost-in-the-model-research/1.0 (isaacmthomp@gmail.com)"}
REQUEST_DELAY = 1.1  # seconds between calls (Wikimedia: be polite)


def wiki_views(term: str, session: requests.Session) -> int:
    """Return total English Wikipedia pageviews for 2024, or 0 if not found."""
    title = term.replace(" ", "_")
    url = WIKI_API.format(title=title)
    try:
        resp = session.get(url, headers=HEADERS, timeout=10)
        if resp.status_code == 404:
            return 0
        resp.raise_for_status()
        items = resp.json().get("items", [])
        return sum(item.get("views", 0) for item in items)
    except Exception:
        return 0


def en_zipf(term: str) -> float:
    """Zipf-scale English frequency (0-8). Uses first token for multi-word terms."""
    word = term.split()[0] if " " in term else term
    return wordfreq.zipf_frequency(word, "en")


def main(dry_run: bool = False) -> None:
    with open(DATA_FILE, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    print(f"Loaded {len(rows)} rows from {DATA_FILE.name}", flush=True)

    if dry_run:
        print("Dry run — exiting before API calls.")
        return

    session = requests.Session()
    seen: dict[str, int] = {}  # cache wiki lookups by term

    def cached_wiki(term: str) -> int:
        if term not in seen:
            seen[term] = wiki_views(term, session)
            time.sleep(REQUEST_DELAY)
        return seen[term]

    results = []
    total = len(rows)
    for i, row in enumerate(rows, 1):
        word = row["word"]
        anchor = row["anchor"]

        results.append({
            "word": word,
            "lang": row["lang"],
            "category": row["category"],
            "anchor": anchor,
            "wiki_views_30d": cached_wiki(word),
            "en_zipf": en_zipf(word),
            "anchor_wiki_views_30d": cached_wiki(anchor),
            "anchor_en_zipf": en_zipf(anchor),
        })

        if i % 20 == 0 or i == total:
            print(f"  {i}/{total} done", flush=True)

    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "word", "lang", "category", "anchor",
        "wiki_views_30d", "en_zipf",
        "anchor_wiki_views_30d", "anchor_en_zipf",
    ]
    with open(OUT_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    print(f"Saved {len(results)} rows -> {OUT_FILE}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    main(dry_run=args.dry_run)
