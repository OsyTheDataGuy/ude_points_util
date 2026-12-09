import unittest
from datetime import date

from bs4 import BeautifulSoup
from ufcstats_discovery import DiscoveryError, Event, parse_event_card

from verify_ufc_card_coverage import (
    UFC_EVENTS,
    official_card_counts,
    require_card_coverage,
    require_fights_imported,
)


QATAR = "https://www.ufc.com/event/qatar"
RIYADH = "https://www.ufc.com/event/riyadh"


class CardCoverageTests(unittest.TestCase):
    def setUp(self):
        self.dataset = [{"event_date": "2026-11-21", "fight_url": "http://ufcstats.com/fight-details/qatar"}]
        self.events = [{"URL": "qatar", "DATE": "2026-11-21"}, {"URL": "riyadh", "DATE": "2026-12-05"}]
        self.official = {date(2026, 11, 21): [(QATAR, 12)], date(2026, 12, 5): [(RIYADH, 14)]}
        self.qatar = [{"EVENT_URL": "qatar"}] * 12
        self.riyadh = [{"EVENT_URL": "riyadh"}] * 14

    def test_complete_cards_pass(self):
        require_card_coverage(self.dataset, self.events, self.qatar + self.riyadh, self.official)

    def test_missing_or_partial_latest_card_fails(self):
        for found, expected in [(0, "[]"), (5, "[5]")]:
            with self.subTest(found=found), self.assertRaises(ValueError) as error:
                require_card_coverage(self.dataset, self.events, self.qatar + self.riyadh[:found], self.official)
            self.assertIn(f"UFC.com completed bout counts [14]; UFCStats discovered {expected}", str(error.exception))

    def test_import_check_uses_stable_fight_path(self):
        fights = [{
            "EVENT": "Qatar", "BOUT": "Fighter A vs. Fighter B",
            "URL": "https://www.ufcstats.com/fight-details/qatar", "IS_NEW": "1",
        }]
        require_fights_imported(self.dataset, fights)
        with self.assertRaisesRegex(ValueError, "Fighter A vs. Fighter B"):
            require_fights_imported([], fights)

    def test_official_index_follows_previous_links_and_ignores_upcoming(self):
        upcoming = "https://www.ufc.com/event/upcoming"
        result = '<div class="c-listing-fight"><div class="c-listing-fight__details--with-results"></div></div>'
        pages = {
            UFC_EVENTS: '<h3 class="c-card-event--result__headline"><a href="/event/upcoming">Upcoming</a></h3>',
            upcoming: f'<time datetime="{date.max}T18:00:00Z"></time><a class="previous" href="/event/riyadh">',
            RIYADH: '<time datetime="2026-12-05T18:00:00Z"></time><a class="previous" href="/event/qatar">Previous</a>' + result * 14,
            QATAR: '<time datetime="2026-11-21T18:00:00Z"></time>' + result * 12,
        }
        parsed = official_card_counts(
            date(2026, 11, 21), lambda url: BeautifulSoup(pages[url], "html.parser"),
        )
        self.assertEqual(parsed, self.official)

    def test_discovery_reads_relative_bout_and_fighter_links(self):
        event = Event("a1bf037613180253", "Riyadh", date(2026, 12, 5), "Riyadh")
        html = """<h2 class="b-content__title">Riyadh</h2><table>
        <thead><tr><th>W/L</th><th>Fighter</th><th>Method</th><th>Round</th><th>Time</th></tr></thead>
        <tbody><tr data-href="/fight-details/87d213d3fe0bfe05">
        <td>Win</td><td><a href="/fighter-details/0000000000000001">Fighter A</a>
        <a href="/fighter-details/0000000000000002">Fighter B</a></td>
        <td>U-DEC</td><td>5</td><td>5:00</td></tr></tbody></table>"""
        bouts, unresolved = parse_event_card(html, event)
        self.assertEqual(bouts["87d213d3fe0bfe05"].results, ("W", "L"))
        self.assertEqual(unresolved, 0)
        with self.assertRaisesRegex(DiscoveryError, "Incomplete fight table row"):
            parse_event_card(html.replace("<td>5:00</td>", ""), event)


if __name__ == "__main__":
    unittest.main()
