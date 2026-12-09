"""Verify UFCStats discovery against completed bouts published on UFC.com."""

import argparse
import csv
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path
from urllib.parse import urljoin, urlsplit
from urllib.request import urlopen

from bs4 import BeautifulSoup


UFC_EVENTS = "https://www.ufc.com/events"


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def fetch_page(url):
    with urlopen(url, timeout=30) as response:
        return BeautifulSoup(response.read(), "html.parser")


def event_link(page, selector, base_url):
    node = page.select_one(selector)
    if node is None:
        return None
    url = urljoin(base_url, node.get("href", ""))
    parts = urlsplit(url)
    if parts.hostname != "www.ufc.com" or not parts.path.startswith("/event/"):
        raise ValueError(f"Invalid UFC.com event link: {url}")
    return url


def official_card_counts(cutoff, get_page=fetch_page):
    index = get_page(UFC_EVENTS)
    url = event_link(index, ".c-card-event--result__headline a", UFC_EVENTS)
    if not url:
        raise ValueError("UFC.com events index has no linked event")

    cards = defaultdict(list)
    dates_seen = set()
    visited = set()
    while url:
        if url in visited:
            raise ValueError(f"UFC.com previous-event links form a cycle at {url}")
        visited.add(url)
        page = get_page(url)
        clock = page.select_one("time[datetime]")
        if clock is None:
            raise ValueError(f"UFC.com event has no date: {url}")
        event_date = date.fromisoformat(clock["datetime"][:10])
        if event_date < cutoff:
            break
        dates_seen.add(event_date)
        completed = page.select(".c-listing-fight .c-listing-fight__details--with-results")
        if completed:
            cards[event_date].append((url, len(completed)))
        elif event_date < date.today():
            raise ValueError(f"Past UFC.com event has no published bout results: {url}")
        url = event_link(page, "a.previous", url)

    if cutoff not in dates_seen or cutoff not in cards:
        raise ValueError(f"UFC.com results could not verify the production cutoff {cutoff}")
    return cards


def require_card_coverage(dataset, event_rows, fight_rows, official_cards):
    cutoff = max(date.fromisoformat(row["event_date"][:10]) for row in dataset)
    dates_by_event = {row["URL"]: date.fromisoformat(row["DATE"]) for row in event_rows}
    counts_by_event = Counter(row["EVENT_URL"] for row in fight_rows)
    discovered = defaultdict(list)
    for url, count in counts_by_event.items():
        event_date = dates_by_event[url]
        if event_date >= cutoff:
            discovered[event_date].append(count)

    errors = []
    for event_date in sorted(official_cards.keys() | discovered.keys()):
        cards = official_cards.get(event_date, [])
        expected = sorted(count for _, count in cards)
        actual = sorted(discovered.get(event_date, []))
        if actual != expected:
            links = ", ".join(url for url, _ in cards) or "no UFC.com result page found"
            errors.append(
                f"{event_date}: UFC.com completed bout counts {expected}; "
                f"UFCStats discovered {actual}. {links}"
            )
    if errors:
        raise ValueError("\n".join(errors))
    print(f"UFC.com coverage matched for {sum(map(len, official_cards.values()))} cards.")


def require_fights_imported(dataset, fight_rows):
    imported = {urlsplit(row["fight_url"]).path.rstrip("/") for row in dataset}
    missing = [
        f'{row["EVENT"]}: {row["BOUT"]} ({row["URL"]})'
        for row in fight_rows
        if row["IS_NEW"] == "1" and urlsplit(row["URL"]).path.rstrip("/") not in imported
    ]
    if missing:
        raise ValueError("Discovered bouts missing from the rebuilt dataset:\n" + "\n".join(missing))
    print("All newly discovered UFCStats bouts are in the rebuilt dataset.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--discovery-dir", type=Path, required=True)
    parser.add_argument("--require-imported", action="store_true")
    args = parser.parse_args()
    try:
        dataset = read_rows(args.dataset)
        fights = read_rows(args.discovery_dir / "ufc_fight_details.csv")
        if args.require_imported:
            require_fights_imported(dataset, fights)
        else:
            cutoff = max(date.fromisoformat(row["event_date"][:10]) for row in dataset)
            events = read_rows(args.discovery_dir / "ufc_event_details.csv")
            require_card_coverage(dataset, events, fights, official_card_counts(cutoff))
    except (OSError, KeyError, ValueError) as error:
        parser.exit(1, f"UFC card coverage check failed: {error}\n")


if __name__ == "__main__":
    main()
