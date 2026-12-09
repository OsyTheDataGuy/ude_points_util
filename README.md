# UDE Points

A custom UFC fighter-ranking system that scores every fight on **how a fighter won, how dominant they were, and who they beat** — not just win/loss. Built to answer two questions: *who is the greatest UFC fighter ever*, and *who is the best right now*.

## What this is

Most win/loss records treat every win identically. UDE Points doesn't: a dominant finish over a top contender earns meaningfully more than a split decision over an unranked opponent, and every component of that judgment is calibrated from the fight data itself rather than hand-picked.

Design principles the scoring engine holds to:
- **Evaluative, not predictive.** This measures accumulated career merit, not a forecasting model or a zero-sum Elo ladder.
- **Non-redundant signals.** Distinct components (finishing rate, power, durability, dominance) are kept separate rather than blended into one number that hides what's actually driving it.
- **No future leakage.** Every calibration is strictly temporal — nothing is fit using data from on or after its own cutoff.
- **Small samples are shrunk, not trusted at face value.** A 3-fight career doesn't get to post a top-10 rate purely because the denominator is tiny.

## How it works

```
raw scraped data  →  dataset_processing_pipeline.py   (merge into one row per fight)
                  →  ude_points_feature_engineering_pipeline.py  (PDI / dominance features)
                  →  ude_points_algorithm.py           (UDE point scoring)
                  →  ude_points_utils.py               (rankings & career analysis)
```

Per fight, in order: a base win/loss value → title and multi-division bonuses → a continuous **dominance adjustment** driven by PDI (Performance Dominance Index — striking, control time, takedowns, submission attempts, and knockdowns blended into one margin) → a method-of-victory residual → streak and title-defense bonuses → an opponent-quality/rating-gap bonus → age adjustments → a rematch adjustment. The scoring engine (v2.6) is locked; everything downstream of it is built without touching how a fight itself gets scored.

## Rankings & analysis available

- **Career GOAT ranking** — `rank_fighters_by_shrunk_ude_rate`: per-fight value generated, Bayesian-shrunk toward the population mean so a short, hot streak doesn't outrank a long, dominant career.
- **Division and gender-scoped rankings** — `rank_fighters_by_shrunk_ude_rate_by_weight_class` / `_by_gender`: the same ranking, scoped to one division or to men's/women's divisions, with the shrinkage prior recomputed for that population.
- **Finishing rate, power, and durability-adjusted power** — three deliberately separate metrics: who finishes fights, who hits hardest, and who hits hardest *against durable opposition specifically*.
- **Rematch history** — every fighter-pair rematch, whether it was immediate, and the outcome.
- **Opponent-similarity matching** — for a fighter's upcoming opponent, finds their most physically- or stylistically-similar past opponents.
- **Fighter status** — active/inactive as of any given date.

Full mechanics, current numbers, and known limitations are in [`canonical_project_state.md`](canonical_project_state.md).

### Featherweight and bantamweight title history

```python
import pandas as pd
from ude_points_utils import title_history

fights = pd.read_csv('current_df.csv', low_memory=False)
ufc_reigns, ufc_title_bouts = title_history(fights, 'FW')
continuous_reigns, continuous_title_bouts = title_history(fights, 'BW', include_wec=True)
```

The first table reports successful defenses by undisputed reign. The second lists title bouts and marks which wins were successful defenses. Use `as_of='YYYY-MM-DD'` to include results through a historical cutoff. [WEC archive and sources](historical/README.md)

## Repo structure

| File | Purpose |
|---|---|
| `dataset_processing_pipeline.py` | ETL — merges raw scraped fight/event/fighter-bio data into one row per fight, with validation |
| `ude_points_feature_engineering_pipeline.py` | Computes PDI and chronological fighter-state features |
| `ude_points_algorithm.py` | The scoring engine itself (locked at v2.6) |
| `ude_points_utils.py` | Rankings, career trajectories, and all analysis functions above |
| `fighter_scrape_new.py` | Incremental UFCStats.com fighter-bio scraper |
| `ude_scrape_new.py` | Incremental UFCStats.com fight-detail scraper |
| `run_refresh.py` | Single entry point chaining ETL → features → scoring → validation |
| `current_df.csv` | **The current production dataset** — one row per fight, fully scored |
| `fighters_df.csv` | Fighter bio data (height/weight/reach/stance/DOB) keyed by UFCStats URL |
| `requirements.txt` | Python dependencies |
| `.github/workflows/refresh_dataset.yml` | The automated weekly refresh (below) |
| `canonical_project_state.md` | Current architecture, scoring mechanics, and design decisions — start here |
| `data_integrity_and_invariants.md` | Data-integrity corrections and load-bearing invariants not obvious from the code |

## Automated weekly refresh

`current_df.csv` and `fighters_df.csv` are kept current by a scheduled GitHub Actions workflow, not by hand:

1. Discovers completed events, bout links and fighter links directly on [UFCStats](https://www.ufcstats.com/statistics/events/completed?page=1). It checks the latest production card and newer cards against the bout counts published on UFC.com. If the sources disagree, the workflow stops before importing the card.
2. Incrementally scrapes new fight results and fighter bios (only what's actually changed — new fighters, fighters who just competed, or profiles still missing a field).
3. Runs the full ETL → feature engineering → scoring pipeline and validates the result against the prior production file. A lost fight, unexpected column change or discovered bout missing from the rebuilt file stops the workflow.
4. Opens a pull request with a validation summary. **Merging the PR is the only manual step** — it updates `current_df.csv` and `fighters_df.csv` in place for the next cycle.

Runs every Tuesday, or on demand via the Actions tab's "Run workflow" button.

## Getting started

```bash
pip install -r requirements.txt
```

```python
import pandas as pd
from ude_points_utils import rank_fighters_by_shrunk_ude_rate, rank_fighters_by_shrunk_ude_rate_by_weight_class

df = pd.read_csv('current_df.csv', low_memory=False)

# Overall GOAT ranking
goats = rank_fighters_by_shrunk_ude_rate(df, prior_strength=10.0, min_fights=10)

# Scoped to one division
lw_goats = rank_fighters_by_shrunk_ude_rate_by_weight_class(df, weight_class='LW', min_fights=10)
```

To run a refresh manually instead of waiting for the schedule:

```bash
playwright install chromium
python ufcstats_discovery.py --dataset current_df.csv --output-dir backups/ufcstats-discovery
python verify_ufc_card_coverage.py --dataset current_df.csv --discovery-dir backups/ufcstats-discovery
python ude_scrape_new.py --fight-details-csv backups/ufcstats-discovery/ufc_fight_details.csv --current-dataset-csv current_df.csv --output latest_fights_df.csv --rounds-output latest_rounds.csv
python fighter_scrape_new.py --tott-csv backups/ufcstats-discovery/ufc_fighter_tott.csv --existing-fighters-csv fighters_df.csv --latest-fights-csv latest_fights_df.csv --output fighters_df.csv
python run_refresh.py --current-dataset current_df.csv --fighters fighters_df.csv --latest-fights latest_fights_df.csv --latest-events backups/ufcstats-discovery/ufc_event_details.csv --previous-production-file current_df.csv --output current_df.csv
python verify_ufc_card_coverage.py --dataset current_df.csv --discovery-dir backups/ufcstats-discovery --require-imported
python fight_rounds.py --live latest_rounds.csv --retry-limit 8
```

## Raw fight rounds

[`fight_rounds.csv`](fight_rounds.csv) has one row per `(fight_url, round_number)`, including the final partial round. Join to `current_df.csv` by `fight_url`. Names, fighter URLs and side numbers follow the fight dataset. Each side has raw landed/attempted strikes (significant, total, head/body/leg and distance/clinch/ground), takedowns landed/attempted, knockdowns, submission attempts, reversals and control seconds. Empty fields mean unavailable. The CSV contains no UDE scores or judging estimates.

The weekly scraper reads round tables from the same fight page as the totals. After the fight refresh, `fight_rounds.py` validates round numbers, both fighters and available count totals against the production row. It retains the checked-in archive, retries a bounded number of unresolved UFCStats pages and lists remaining gaps in the job log. Existing rows survive retries. Repeated runs with no additions leave the file byte-identical. To reconstruct a historical output from the pinned Greco archive, pass its files as `--details ufc_fight_details.csv --archive ufc_fight_stats.csv`.

**Control clocks:** Round clocks and the separately reported fight totals sometimes differ. Preserve the reported round seconds. Archive differences larger than one second per round of the bout require a direct round-page check. The refresh summary counts fighters’ bouts with any clock discrepancy once per fight and the log identifies larger differences by fight URL and side. In the initial backfill, 3,272 of 8,733 fights differed on at least one clock; all but one differed by six seconds or less on either side. For [Tukhugov–Murphy](http://ufcstats.com/fight-details/bef4df43d6052a02), the round sums differ from the production clocks by +555 and −558 seconds respectively. Exclude that bout from control-time comparisons unless the discrepancy is resolved.

The initial 20,805 rows cover all 8,733 production fights through November 14, 2026. They use the [pinned round archive](https://github.com/Greco1899/scrape_ufc_stats/tree/e87487e35b0c8526f4fcf56997de7f8f96472d06) and direct UFCStats pages for gaps. Run `python -m unittest test_fight_rounds` for the known-answer and refresh checks.

## Data source

Fight and fighter data originates from [UFCStats](https://www.ufcstats.com). The original historical data used [greco1899's scrape_ufc_stats](https://github.com/Greco1899/scrape_ufc_stats). This project's own scrapers handle weekly discovery, scraping and bio enrichment.
