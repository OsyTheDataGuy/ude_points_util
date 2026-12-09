"""Discover recent completed UFCStats cards for the incremental scrapers."""

import argparse
import csv
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
import re
from urllib.parse import urlsplit

from bs4 import BeautifulSoup


COMPLETED_EVENTS_URL = "https://www.ufcstats.com/statistics/events/completed"
EVENT_LINK_SELECTOR = 'a[href*="/event-details/"]'
FIGHTER_LINK_SELECTOR = 'a[href*="/fighter-details/"]'
FIGHT_LINK_SELECTOR = 'a[href*="/fight-details/"]'
OVERLAP_DAYS = 28
EVENT_FIELDS = ("EVENT", "URL", "DATE", "LOCATION", "BOUT_COUNT", "UNRESOLVED_COUNT")
FIGHT_FIELDS = (
    "EVENT", "BOUT", "URL", "EVENT_URL", "FIGHTER_1", "FIGHTER_2",
    "FIGHTER_1_URL", "FIGHTER_2_URL", "RESULT_1", "RESULT_2", "IS_NEW",
)
FIGHTER_FIELDS = ("FIGHTER", "URL")


class DiscoveryError(ValueError):
    """The source or baseline did not establish a valid discovery result."""


@dataclass(frozen=True)
class Event:
    id: str
    name: str
    day: date
    location: str


@dataclass(frozen=True)
class Bout:
    id: str
    fighter_ids: tuple[str, str]
    fighter_names: tuple[str, str]
    results: tuple[str, str]


@dataclass
class Baseline:
    event_days: dict[str, date]
    event_urls: dict[str, str]
    fight_urls: dict[str, str]
    fighter_urls: dict[str, str]
    card_fights: dict[str, set[str]]


def source_id(url, kind):
    parsed = urlsplit(url.strip())
    match = re.fullmatch(rf"/{kind}-details/([a-fA-F0-9]{{16}})/?", parsed.path)
    valid_origin = (
        (not parsed.scheme and not parsed.netloc)
        or (parsed.scheme in {"", "http", "https"} and parsed.netloc.lower() in {"ufcstats.com", "www.ufcstats.com"})
    )
    if not match or not valid_origin:
        raise DiscoveryError(f"Invalid UFCStats {kind} URL: {url!r}")
    return match.group(1).lower()


def dataset_url(kind, identifier):
    return f"http://ufcstats.com/{kind}-details/{identifier}"


def read_baseline(path):
    event_days = {}
    event_urls = {}
    fight_urls = {}
    fighter_urls = {}
    card_fights = defaultdict(set)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        required = {
            "event_date", "event_url", "fight_url",
            "fighter_url_fighter_1", "fighter_url_fighter_2",
        }
        missing = required.difference(rows.fieldnames or ())
        if missing:
            raise DiscoveryError(f"Baseline columns missing: {', '.join(sorted(missing))}")
        for row in rows:
            event_id = source_id(row["event_url"], "event")
            fight_id = source_id(row["fight_url"], "fight")
            day = date.fromisoformat(row["event_date"])
            if fight_id in fight_urls or event_days.setdefault(event_id, day) != day:
                raise DiscoveryError(f"Conflicting baseline identifiers at CSV line {rows.line_num}")
            event_urls.setdefault(event_id, row["event_url"])
            fight_urls[fight_id] = row["fight_url"]
            card_fights[event_id].add(fight_id)
            for column in ("fighter_url_fighter_1", "fighter_url_fighter_2"):
                if row[column]:
                    fighter_urls.setdefault(source_id(row[column], "fighter"), row[column])
    if not event_days:
        raise DiscoveryError("Discovery needs a populated fight dataset as a baseline")
    return Baseline(event_days, event_urls, fight_urls, fighter_urls, dict(card_fights))


def clean_text(node):
    return " ".join(node.stripped_strings).strip() if node else ""


def parse_day(text):
    try:
        return datetime.strptime(text, "%B %d, %Y").date()
    except ValueError:
        try:
            return date.fromisoformat(text)
        except ValueError as error:
            raise DiscoveryError(f"Invalid UFCStats event date: {text!r}") from error


def parse_completed_events(html):
    page = BeautifulSoup(html, "html.parser")
    table = page.select_one("table.b-statistics__table-events")
    if not table:
        raise DiscoveryError("UFCStats completed event index is missing its events table")
    events = {}
    for row in table.select("tbody tr"):
        links = row.select(EVENT_LINK_SELECTOR)
        if not links:
            continue
        cells = row.find_all("td", recursive=False)
        if not cells:
            continue
        link = links[0]
        event_id = source_id(link["href"], "event")
        day = clean_text(row.select_one(".b-statistics__date, time"))
        if not day and len(cells) > 2:
            day = clean_text(cells[1])
        name = clean_text(link)
        location = clean_text(cells[-1])
        if len(cells) < 2 or not name or not location or event_id in events:
            raise DiscoveryError(f"Invalid or duplicate completed event: {event_id}")
        events[event_id] = Event(event_id, name, parse_day(day), location)
    if not events:
        raise DiscoveryError("UFCStats completed event index has no valid event rows")
    return events


RESULT_CODE = {
    "w": "W", "win": "W", "l": "L", "loss": "L",
    "d": "D", "draw": "D", "nc": "NC", "no contest": "NC", "no-contest": "NC",
}
RESULT_PAIRS = {("W", "L"), ("L", "W"), ("D", "D"), ("NC", "NC")}
BLANK_RESULTS = {"", "-", "--", "—", "n/a", "tbd", "vs", "vs."}


def parse_results(cell):
    flags = cell.select(".b-flag__inner")
    labels = [clean_text(flag).casefold() for flag in flags]
    if not labels:
        labels = [text.strip().casefold() for text in cell.stripped_strings]
    labels = [label for label in labels if label not in BLANK_RESULTS]
    if not labels:
        return ()
    try:
        codes = tuple(RESULT_CODE[label] for label in labels)
    except KeyError as error:
        raise DiscoveryError(f"Unrecognized UFCStats result: {labels!r}") from error
    if len(codes) == 1:
        codes = {"W": ("W", "L"), "L": ("L", "W"), "D": ("D", "D"), "NC": ("NC", "NC")}[codes[0]]
    if codes not in RESULT_PAIRS:
        raise DiscoveryError(f"Inconsistent UFCStats result pair: {labels!r}")
    return codes


def fight_row_id(row):
    candidates = [row.get("data-link"), row.get("data-href")]
    candidates.extend(link["href"] for link in row.select(FIGHT_LINK_SELECTOR))
    fight_ids = {source_id(url, "fight") for url in candidates if url}
    if len(fight_ids) > 1:
        raise DiscoveryError(f"Conflicting fight URLs in one row: {sorted(fight_ids)}")
    return next(iter(fight_ids), None)


def parse_event_card(html, event):
    page = BeautifulSoup(html, "html.parser")
    title = page.select_one("h2.b-content__title, h1")
    if clean_text(title).casefold() != event.name.casefold():
        raise DiscoveryError(f"Wrong or missing card title for {event.name!r}: {clean_text(title)!r}")

    tables = []
    for table in page.select("table"):
        headers = {clean_text(cell).casefold(): i for i, cell in enumerate(table.select("thead th"))}
        if {"w/l", "fighter", "method", "round", "time"} <= headers.keys():
            tables.append((table, headers))
    if len(tables) != 1:
        raise DiscoveryError(f"Expected one fight-results table for {event.name}, found {len(tables)}")

    table, headers = tables[0]
    bouts = {}
    unresolved = 0
    for row in table.select("tbody tr"):
        cells = row.find_all("td", recursive=False)
        if not cells:
            continue
        if len(cells) <= max(headers.values()):
            raise DiscoveryError(f"Incomplete fight table row for {event.name}")
        results = parse_results(cells[headers["w/l"]])
        if not results:
            unresolved += 1
            continue

        fight_id = fight_row_id(row)
        fighter_links = cells[headers["fighter"]].select(FIGHTER_LINK_SELECTOR)
        fighter_ids = tuple(source_id(link["href"], "fighter") for link in fighter_links)
        fighter_names = tuple(clean_text(link) for link in fighter_links)
        method = clean_text(cells[headers["method"]])
        round_text = clean_text(cells[headers["round"]])
        fight_time = clean_text(cells[headers["time"]])
        if (
            not fight_id or fight_id in bouts or len(set(fighter_ids)) != 2
            or len(fighter_ids) != 2 or not all(fighter_names)
            or method.casefold() in BLANK_RESULTS or not re.fullmatch(r"[1-9]\d*", round_text)
            or not re.fullmatch(r"\d+:[0-5]\d", fight_time)
        ):
            raise DiscoveryError(f"Invalid completed bout row for {event.name}: {fight_id}")
        bouts[fight_id] = Bout(fight_id, fighter_ids, fighter_names, results)
    if not bouts:
        raise DiscoveryError(f"No completed bouts on the completed card for {event.name}")
    return bouts, unresolved


def select_recent_events(events, baseline, today):
    latest = max(baseline.event_days.values())
    if latest > today:
        raise DiscoveryError(f"Baseline contains a future event date: {latest}")
    start = latest - timedelta(days=OVERLAP_DAYS)
    recent = {
        event.id: event for event in events.values()
        if start <= event.day <= today and "road to ufc" not in event.name.casefold()
    }
    for event_id, day in baseline.event_days.items():
        if day >= start and (event_id not in recent or recent[event_id].day != day):
            raise DiscoveryError(f"Completed index is missing stored event {event_id} ({day})")
    return sorted(recent.values(), key=lambda event: (event.day, event.id))


def checked_card(html, event, baseline):
    bouts, unresolved = parse_event_card(html, event)
    missing = baseline.card_fights.get(event.id, set()) - bouts.keys()
    if missing:
        raise DiscoveryError(f"{event.name} is missing stored bout IDs: {', '.join(sorted(missing))}")
    misplaced = (bouts.keys() & baseline.fight_urls.keys()) - baseline.card_fights.get(event.id, set())
    if misplaced:
        raise DiscoveryError(f"{event.name} contains bout IDs stored on another card: {', '.join(sorted(misplaced))}")
    return bouts, unresolved


def fetch_and_parse(page, url, selector, parse):
    from playwright.sync_api import Error as BrowserError

    last_error = None
    for attempt in range(3):
        try:
            response = page.goto(url, wait_until="domcontentloaded", timeout=30_000)
            if response is None or response.status >= 500:
                raise DiscoveryError(f"Navigation failed with status {getattr(response, 'status', None)}")
            page.wait_for_selector(selector, state="attached", timeout=20_000)
            # Partial browser responses can contain plausible table rows but lack the footer.
            page.wait_for_selector("footer", state="attached", timeout=5_000)
            expected = urlsplit(url)
            actual = urlsplit(page.url)
            if actual.hostname not in {"ufcstats.com", "www.ufcstats.com"} or actual.path != expected.path:
                raise DiscoveryError(f"Unexpected final UFCStats page: {page.url}")
            return parse(page.content())
        except (BrowserError, DiscoveryError) as error:
            last_error = error
            if attempt < 2:
                print(f"Retrying UFCStats page {url}: {error}", flush=True)
    raise DiscoveryError(f"Could not validate the UFCStats page {url}: {last_error}") from last_error


def discover_recent_events(page, baseline, today):
    overlap_start = max(baseline.event_days.values()) - timedelta(days=OVERLAP_DAYS)
    events = {}
    page_number = 1
    while True:
        url = COMPLETED_EVENTS_URL if page_number == 1 else f"{COMPLETED_EVENTS_URL}?page={page_number}"
        index_page = fetch_and_parse(page, url, "tr " + EVENT_LINK_SELECTOR, parse_completed_events)
        if events.keys() & index_page.keys():
            raise DiscoveryError(f"Completed event index repeats events on page {page_number}")
        events.update(index_page)
        if min(event.day for event in index_page.values()) <= overlap_start:
            return select_recent_events(events, baseline, today)
        page_number += 1


def discover(page, baseline, today):
    events = discover_recent_events(page, baseline, today)
    event_rows = []
    fight_rows = []
    fighter_rows = {}
    observed_fights = set()
    for event in events:
        event_url = baseline.event_urls.get(event.id, dataset_url("event", event.id))
        bouts, unresolved = fetch_and_parse(
            page, f"https://www.ufcstats.com/event-details/{event.id}?page=all", "table tbody tr td",
            lambda html: checked_card(html, event, baseline),
        )
        event_rows.append((event.name, event_url, event.day, event.location, len(bouts), unresolved))
        for bout in bouts.values():
            if bout.id in observed_fights:
                raise DiscoveryError(f"Fight {bout.id} appears on multiple completed cards")
            observed_fights.add(bout.id)
            fight_url = baseline.fight_urls.get(bout.id, dataset_url("fight", bout.id))
            fighter_urls = [
                baseline.fighter_urls.get(id_, dataset_url("fighter", id_)) for id_ in bout.fighter_ids
            ]
            fight_rows.append((
                event.name, " vs. ".join(bout.fighter_names), fight_url, event_url,
                *bout.fighter_names, *fighter_urls, *bout.results, int(bout.id not in baseline.fight_urls),
            ))
            for fighter_id, name, url in zip(bout.fighter_ids, bout.fighter_names, fighter_urls):
                fighter_rows[fighter_id] = (name, url)
    return event_rows, fight_rows, fighter_rows.values()


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(fields)
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--browser-channel", help="Optional Playwright browser channel, such as chrome")
    args = parser.parse_args()

    from playwright.sync_api import Error as BrowserError, sync_playwright

    try:
        baseline = read_baseline(args.dataset)
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True, channel=args.browser_channel)
            try:
                events, fights, fighters = discover(browser.new_page(), baseline, datetime.now(timezone.utc).date())
            finally:
                browser.close()
        args.output_dir.mkdir(parents=True, exist_ok=True)
        write_csv(args.output_dir / "ufc_event_details.csv", EVENT_FIELDS, events)
        write_csv(args.output_dir / "ufc_fight_details.csv", FIGHT_FIELDS, fights)
        write_csv(args.output_dir / "ufc_fighter_tott.csv", FIGHTER_FIELDS, fighters)
    except (ValueError, OSError, BrowserError) as error:
        parser.exit(1, f"UFCStats discovery failed: {error}\n")

    new_fights = sum(row[-1] for row in fights)
    print(f"UFCStats discovery found {len(events)} completed cards, {len(fights)} bouts and {new_fights} new fights.")


if __name__ == "__main__":
    main()
