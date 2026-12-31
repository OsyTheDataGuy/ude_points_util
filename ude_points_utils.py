# -*- coding: utf-8 -*-
# import packages
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sb
import os
import re
from datetime import date, datetime
from pathlib import Path
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from ude_points_algorithm import is_no_score_fight
from ude_contender_utils import (
    ContenderPolicy, DEFAULT_CONTENDER_POLICY, DEFAULT_TITLE_PRIORITY,
    current_division_win_run, assess_contender_qualification,
    prioritize_title_contenders, fight_down_pool_decision, attribute_catchweight_divisions,
)

'''0. Fighter identity'''

# A fighter is identified by fighter_url, never by name. UFCStats names are
# not stable ids: some fighters change name mid-career (Waldo Cortes-Acosta
# -> Waldo Cortes Acosta, fighter_url=fc08099550072fe4), and two different
# fighters can share one name (Bruno Silva: 12ebd7d157e91701 and
# 294aa73dbf37d281). Matching on name splits the first kind of career in
# two and merges the second kind into one.

_URL_COLS = ['fighter_url_fighter_1', 'fighter_url_fighter_2']


def resolve_fighter_url(df, fighter):
    """
    The fighter_url for `fighter`, given as a name (any name they have
    fought under), a full fighter_url, or its 16-character id.

    Returns None when df has no fights for them (e.g. df is filtered to
    before their debut). Raises ValueError when a name belongs to more than
    one fighter -- pass the fighter_url or its id instead.
    """
    fighter = str(fighter)
    for url in pd.unique(df[_URL_COLS].values.ravel()):
        if fighter == url or fighter == str(url).rstrip('/').split('/')[-1]:
            return url

    urls = set(df.loc[df['fighter_1'] == fighter, 'fighter_url_fighter_1']) | \
           set(df.loc[df['fighter_2'] == fighter, 'fighter_url_fighter_2'])
    if not urls:
        return None
    if len(urls) > 1:
        raise ValueError(f"'{fighter}' is the name of {len(urls)} different fighters: {sorted(urls)}. "
                         "Pass the fighter_url (or its 16-character id) instead.")
    return urls.pop()


def with_one_name_per_fighter(df):
    """
    Copy of df where fighter_1/fighter_2 hold exactly one name per
    fighter_url, so any code that groups by name groups by fighter.

    The name used is the one from the fighter's most recent fight in df.
    If two different fighters end up with the same name, the fighter_url
    id is appended to keep them apart: 'Bruno Silva (294aa73dbf37d281)'.
    """
    both_sides = pd.concat([
        df[['event_date', 'fight_url', f'fighter_{s}', f'fighter_url_fighter_{s}']]
        .set_axis(['event_date', 'fight_url', 'name', 'url'], axis=1)
        for s in (1, 2)
    ])
    latest = (both_sides.sort_values(['event_date', 'fight_url'], kind='stable')
              .drop_duplicates('url', keep='last').set_index('url')['name'])

    # Disambiguate a name that two or more fighters share.
    shared = latest[latest.duplicated(keep=False)].index
    for url in shared:
        latest[url] = f"{latest[url]} ({str(url).rstrip('/').split('/')[-1]})"

    out = df.copy()
    for s in (1, 2):
        out[f'fighter_{s}'] = out[f'fighter_url_fighter_{s}'].map(latest)
    return out


'''1. Functions to Create Fighter Career Dataset'''
CAREER_RANK_COLUMNS = ['ranking_date', 'own_status', 'own_rank', 'own_rank_wc',
                       'opp_status', 'opp_rank', 'opp_rank_wc', 'opp_rank_today', 'opp_rank_today_wc']


def add_career_ranks(career, ranks):
    """
    Adds both fighters' UFC ranking standing as at each fight to a career table.

    ranks is the private rankings file fight_ranks.csv (one row per fighter per
    fight, keyed by fight_id and fighter_id, the short UFCStats ids). It is not
    in this repo: its source's terms forbid sharing the data, so load it from
    your own storage. Fights it doesn't cover (e.g. newer than the file) get
    blank rank columns; fights before 2013-02-04 say "no rankings yet".
    """
    missing = set(CAREER_RANK_COLUMNS + ['fight_id', 'fighter_id']) - set(ranks.columns)
    if missing:
        raise ValueError(f'ranks is missing columns {sorted(missing)}: pass fight_ranks.csv')
    r = ranks[['fight_id', 'fighter_id'] + CAREER_RANK_COLUMNS]
    if r.duplicated(['fight_id', 'fighter_id']).any():
        raise ValueError('ranks has more than one row for a fighter in a fight')
    keys = pd.DataFrame({'fight_id': career['fight_url'].str.split('/').str[-1],
                         'fighter_id': career['fighter_url'].str.split('/').str[-1]}, index=career.index)
    merged = keys.merge(r, on=['fight_id', 'fighter_id'], how='left')
    merged.index = career.index
    return pd.concat([career, merged[CAREER_RANK_COLUMNS]], axis=1)


def create_fighter_career_dataset(df, fighter_name, ranks=None):
    """
    Creates a dataset of the specified fighter's career.

    Args:
    - df (pd.DataFrame): The full dataset of all fights.
    - fighter_name (str): The fighter -- a name, fighter_url or its id
      (see resolve_fighter_url). Matched by fighter_url, so a career filed
      under two names comes back whole.
    - ranks (pd.DataFrame, optional): the private fight_ranks.csv. When given,
      each fight also shows both fighters' UFC ranking standing that week
      (see add_career_ranks). Without it the result is unchanged.

    Returns:
    - pd.DataFrame: A new dataset containing the career details of the fighter.
      Empty (0 rows) if fighter_name has no fights in df -- this isn't only
      "the fighter doesn't exist": df is frequently a pre-as_of-filtered
      subset (see generate_fighter_profile), and a fighter's own UFC debut
      is on or after that as_of date on every such call, correctly, by
      definition. Guarded explicitly (see below) rather than left to fail
      naturally, because it didn't fail naturally -- see that guard's
      comment for what actually happened before this existed.
    """
    fighter_url = resolve_fighter_url(df, fighter_name)
    fighter_fights = filter_fighter_fights(df, fighter_url) if fighter_url else df.iloc[0:0]
    if fighter_fights.empty:
        # extract_fighter_details_programmatically builds its output via
        # df.apply(..., result_type='expand') -- which never runs the
        # lambda at all on a 0-row input, so pandas has nothing to infer
        # the target columns from and hands back fighter_fights' own
        # UNPROCESSED columns (still 'Height (m)_fighter_1', never
        # renamed to the plain 'Height (m)' the rest of this chain
        # expects) instead of an empty frame shaped like a real result.
        # create_diff_columns then reads for a column that was never
        # created and throws a KeyError -- confusing, and one level
        # removed from the actual problem. Found for real: calling
        # generate_fighter_profile(df, 'Arman Tsarukyan', as_of='2019-04-20')
        # (his actual UFC debut date) crashed exactly this way instead of
        # raising the clean, documented "no fights found" ValueError that
        # function's own docstring promises -- that ValueError checks
        # THIS function's return value, which never arrived, because this
        # function died first. Returning the empty frame immediately,
        # before any of that broken machinery runs, is what lets that
        # existing check actually fire as designed.
        return fighter_fights
    fighter_details = extract_fighter_details_programmatically(fighter_fights, fighter_url)
    opponent_details = extract_opponent_details_programmatically(fighter_fights, fighter_url)
    final_dataset = reorganize_fight_data_programmatically(fighter_fights, fighter_details, opponent_details)
    final_dataset = create_diff_columns(final_dataset)
    if ranks is not None:
        final_dataset = add_career_ranks(final_dataset, ranks)

    return final_dataset

def filter_fighter_fights(df, fighter_name):
    """
    Filters the dataset to include only fights involving the specified fighter.

    Args:
    - df (pd.DataFrame): The full dataset of all fights.
    - fighter_name (str): The fighter -- a name, fighter_url or its id
      (see resolve_fighter_url).

    Returns:
    - pd.DataFrame: Filtered dataset with only the fights involving the
      fighter, matched by fighter_url. Empty if they have no fights in df.
    """
    fighter_url = resolve_fighter_url(df, fighter_name)
    return df[(df['fighter_url_fighter_1'] == fighter_url) | (df['fighter_url_fighter_2'] == fighter_url)].copy()

def extract_fighter_details_programmatically(df, fighter_url):
    """
    Extracts dynamic details of the specified fighter from each fight.

    Args:
    - df (pd.DataFrame): Filtered dataset of the fighter's fights.
    - fighter_url (str): The fighter's fighter_url.

    Returns:
    - pd.DataFrame: DataFrame containing fighter details for each fight.
    """
    # Create a mask to identify if the fighter is in fighter_1 or fighter_2 columns
    is_fighter_1 = df['fighter_url_fighter_1'] == fighter_url

    # Identify all columns that contain '_fighter_1' or '_fighter_2', except 'fighter_1' and 'fighter_2'
    fighter_columns = [col for col in df.columns if ('fighter_1' in col or 'fighter_2' in col) and col not in ['fighter_1', 'fighter_2']]

    # Dynamically create a dictionary of opponent-specific stats
    fighter_stats = df.apply(
        lambda row: {
            'fighter': row['fighter_1'] if is_fighter_1[row.name] else row['fighter_2'],
            'age': row['fight_day_age (yrs)_fighter_1'] if is_fighter_1[row.name] else row['fight_day_age (yrs)_fighter_2'],
            **{
                col.replace('_fighter_1', '').replace('_fighter_2', ''): 
                # Find the column from fighter_columns that matches the cleaned column and contains '_fighter_2' or '_fighter_1'
                row[col if 'fighter_1' in col else col.replace('_fighter_2', '_fighter_1')] if is_fighter_1[row.name] 
                else row[col if 'fighter_2' in col else col.replace('_fighter_1', '_fighter_2')]
                for col in fighter_columns
            }
        }, axis=1, result_type='expand'
    )

    return fighter_stats


def extract_opponent_details_programmatically(df, fighter_url):
    """
    Extracts dynamic details of the opponent from each fight.

    Args:
    - df (pd.DataFrame): Filtered dataset of the fighter's fights.
    - fighter_url (str): The fighter's fighter_url.

    Returns:
    - pd.DataFrame: DataFrame containing opponent details for each fight.
    """
    # Create a mask to identify if the fighter is in fighter_1 or fighter_2 columns
    is_fighter_1 = df['fighter_url_fighter_1'] == fighter_url

    # Identify all columns that contain '_fighter_1' or '_fighter_2', except 'fighter_1' and 'fighter_2'
    fighter_columns = [col for col in df.columns if ('fighter_1' in col or 'fighter_2' in col) and col not in ['fighter_1', 'fighter_2']]

    # Dynamically create a dictionary of opponent-specific stats
    opponent_stats = df.apply(
        lambda row: {
            'opponent': row['fighter_2'] if is_fighter_1[row.name] else row['fighter_1'],
            'opponent_age': row['fight_day_age (yrs)_fighter_2'] if is_fighter_1[row.name] else row['fight_day_age (yrs)_fighter_1'],
            **{
                'opponent_' + col.replace('_fighter_1', '').replace('_fighter_2', ''): 
                # Find the column from fighter_columns that matches the cleaned column and contains '_fighter_2' or '_fighter_1'
                row[col if 'fighter_2' in col else col.replace('_fighter_1', '_fighter_2')] if is_fighter_1[row.name] 
                else row[col if 'fighter_1' in col else col.replace('_fighter_2', '_fighter_1')]
                for col in fighter_columns
            }
        }, axis=1, result_type='expand'
    )

    return opponent_stats

def reorganize_fight_data_programmatically(df, fighter_details, opponent_details):
    """
    Reorganizes and combines fight data into the final dataset structure.

    Args:
    - df (pd.DataFrame): Filtered dataset of the fighter's fights.
    - fighter_details (pd.DataFrame): Fighter stats and details.
    - opponent_details (pd.DataFrame): Opponent stats and details.

    Returns:
    - pd.DataFrame: Final dataset with organized fight data.
    """
    shared_cols = [col for col in df.columns if 'fighter_1' not in col and 'fighter_2' not in col]
    fight_data = pd.concat([df[shared_cols], fighter_details, opponent_details], axis=1)
    return fight_data.reset_index(drop=True)


def reorganize_fight_data(df, fighter_details, opponent_details):
    """
    Reorganizes and combines fight data into the final dataset structure.

    Args:
    - df (pd.DataFrame): Filtered dataset of the fighter's fights.
    - fighter_details (pd.DataFrame): Fighter stats and details.
    - opponent_details (pd.DataFrame): Opponent stats and details.

    Returns:
    - pd.DataFrame: Final dataset with organized fight data.
    """
    fight_data = pd.concat([df[['event_date', 'event_name', 'event_url', 'bout', 'fight_url', 'weight_class', 'weight_class_cleaned','is_title_bout',
                                'time_format', 'match_format_rounds', 'is_rematch', 'method', 'method_mapped', 'time', 'time_in_mins',
                                'round_ended', 'total_time_in_mins', 'who_won_striking', 'who_won_wrestling', 'who_won_grappling', 'who_won_control',
                                'who_won_standing_danger', 'dominant_fighter', 'phases_won']], fighter_details, opponent_details], axis=1)
    return fight_data.reset_index(drop=True)

def create_diff_columns(df):
    """
    Create height_diff, reach_diff, and age_diff columns in the final dataset structure

    Args:
    - df (pd.DataFrame): Final dataset with organized fight data.

    Returns:
    - pd.DataFrame: Final dataset with height_diff, reach_diff, and age_diff columns.
    """
    df['height_diff'] = df['Height (m)'] - df['opponent_Height (m)']
    df['reach_diff'] = df['Reach (in)'] - df['opponent_Reach (in)']
    df['age_diff'] = df['age'] - df['opponent_age']

    return df.sort_values(by='event_date', ascending=False).reset_index(drop=True)

# Create function that takes a fighter's name and returns their dataset, their total opponent_sig_strikes_landed and opponent_total_strikes_landed, their mean and median opponent_sig_strikes_landed
def fighter_stats(df, fighter_name):
    fighter_stats = create_fighter_career_dataset(df, fighter_name)
    total_sig_strikes_absorbed = fighter_stats['opponent_sig_strikes_landed'].sum()
    total_fights = fighter_stats.shape[0]
    mean_opponent_sig_strikes_landed = fighter_stats['opponent_sig_strikes_landed'].mean()
    median_opponent_sig_strikes_landed = fighter_stats['opponent_sig_strikes_landed'].median()

    return fighter_stats, total_sig_strikes_absorbed, total_fights, mean_opponent_sig_strikes_landed, median_opponent_sig_strikes_landed


'''2. Functions to Create Championship Reigns and Contendership Datasets'''
# Every undisputed reign as a date range (for reign lengths and time-as-champion)
def undisputed_reigns(df, title_changes, as_of):
    """One row per undisputed reign: fighter_url, fighter, weight_class_cleaned, start, end, end_reason.

    A reign starts with an undisputed title-bout win entered without the belt, or a
    'promoted' event in title_changes. It ends at the first of: a loss in an undisputed
    title bout in that division, a stripped/vacated event, an undisputed title bout in
    that division without him (update_champion_status's succession rule), or as_of
    (end_reason 'holding'). Uses the same rules as update_champion_status, so a fight
    inside a reign is entered with is_champion == 2. Only bouts and off-cage
    events through as_of (inclusive) contribute to the history.
    """
    cutoff = pd.Timestamp(as_of)
    if pd.isna(cutoff):
        raise ValueError('A valid reign cutoff is required')
    t = df[df['is_title_bout'] == 2]
    t = t.loc[pd.to_datetime(t['event_date']).le(cutoff)]
    title_changes = title_changes.loc[title_changes['date'].le(cutoff)]
    sides = []
    for s, o in (('1', '2'), ('2', '1')):
        sides.append(pd.DataFrame({'date': pd.to_datetime(t['event_date']), 'wc': t['weight_class_cleaned'],
                                   'fight': t['fight_url'], 'url': t[f'fighter_url_fighter_{s}'],
                                   'name': t[f'fighter_{s}'], 'champ': t[f'is_champion_fighter_{s}'],
                                   'res': t[f'fight_result_fighter_{s}']}))
    S = pd.concat(sides)
    names = {**dict(zip(title_changes['fighter_url'], title_changes['fighter'])), **dict(zip(S['url'], S['name']))}
    starts = [(r.url, r.wc, r.date) for r in S[(S['res'] == 'W') & (S['champ'] != 2)].itertuples()]
    promoted = title_changes[title_changes['event'] == 'promoted']
    starts += [(e.fighter_url, e.weight_class_cleaned, e.date) for e in promoted.itertuples()]
    off = title_changes[title_changes['event'].isin(['stripped', 'vacated'])]
    rows = []
    for url, wc, start in starts:
        later = S[(S['wc'] == wc) & (S['date'] > start)]
        ends = [(cutoff, 'holding')]
        ends += [(d, 'lost') for d in later[(later['url'] == url) & (later['res'] == 'L')]['date']]
        ends += [(e.date, e.event) for e in off[(off['fighter_url'] == url) & (off['weight_class_cleaned'] == wc)
                                                 & (off['date'] > start)].itertuples()]
        without = later.groupby('fight').filter(lambda g: url not in set(g['url']))
        ends += [(d, 'succession') for d in without['date']]
        end, reason = min(ends, key=lambda x: x[0])
        rows.append({'fighter_url': url, 'fighter': names[url], 'weight_class_cleaned': wc,
                     'start': start, 'end': end, 'end_reason': reason})
    columns = ['fighter_url', 'fighter', 'weight_class_cleaned', 'start', 'end', 'end_reason']
    return pd.DataFrame(rows, columns=columns).sort_values(['start', 'weight_class_cleaned']).reset_index(drop=True)

def title_history(df, division, *, include_wec=False, as_of=None):
    """Return (undisputed reigns with defense counts, chronological title bouts).

    The default follows UFC belt history, including the UFC title acquisition
    at WEC 53. Set include_wec=True for continuous WEC-to-UFC history in FW or
    BW. The optional as_of date includes bouts through that day.
    """
    from fight_rounds import id_from_url
    from ude_points_feature_engineering_pipeline import (
        load_title_changes, update_champion_status, update_title_defenses,
    )

    archive_paths = {'FW': 'wec_featherweight', 'BW': 'wec_bantamweight'}
    if division not in archive_paths:
        raise ValueError('Title history supports FW and BW')

    fields = ['event_date', 'event_name', 'fight_url', 'weight_class_cleaned', 'is_title_bout',
              'fighter_1', 'fighter_url_fighter_1', 'fight_result_fighter_1',
              'fighter_2', 'fighter_url_fighter_2', 'fight_result_fighter_2']
    dates = pd.to_datetime(df['event_date'])
    cutoff = dates.max() if as_of is None else pd.Timestamp(as_of)
    archive_dir = Path(__file__).resolve().parent / 'historical' / archive_paths[division]
    archive = pd.read_csv(archive_dir / 'title_bouts.csv', parse_dates=['event_date'])
    crossover = archive[archive['ufc_title_acquisition'].eq(1)]
    bouts = df.loc[df['weight_class_cleaned'].eq(division) & df['is_title_bout'].gt(0)
                   & ~df['event_name'].str.startswith('WEC ', na=False), fields].copy()
    historical = archive if include_wec else crossover
    bouts['event_date'] = pd.to_datetime(bouts['event_date'])
    bouts['ufc_title_acquisition'] = 0
    if not historical.empty:
        bouts = pd.concat([historical.assign(weight_class_cleaned=division, is_title_bout=2), bouts],
                          ignore_index=True)
    bouts = bouts[bouts['event_date'].le(cutoff)]
    bouts = bouts.loc[~bouts['fight_url'].map(id_from_url).duplicated()]
    bouts = bouts.sort_values(['event_date', 'fight_url']).reset_index(drop=True)

    changes = load_title_changes()
    changes = changes.loc[changes['weight_class_cleaned'].eq(division) & changes['date'].le(cutoff)]
    promoted = changes['event'].eq('promoted')
    # The existing dataset uses an off-cage promotion to represent the WEC 53
    # result. The report has the bout itself, so its result supplies the transfer.
    crossover_keys = pd.MultiIndex.from_frame(crossover[['event_date', 'fighter_url_fighter_1']])
    represented = pd.MultiIndex.from_frame(changes[['date', 'fighter_url']]).isin(crossover_keys)
    if include_wec:
        # Aldo already holds the featherweight belt in the continuous view.
        represented = changes['note'].str.startswith('WEC champion given') | represented
    changes = changes.loc[~(promoted & represented)]

    bouts = update_title_defenses(update_champion_status(bouts, changes))
    if bouts.empty and not changes['event'].eq('promoted').any():
        reigns = pd.DataFrame(columns=['fighter_url', 'fighter', 'weight_class_cleaned', 'start', 'end', 'end_reason'])
    else:
        reigns = undisputed_reigns(bouts, changes, cutoff)
    defenses = {}
    for side in ('1', '2'):
        won = (bouts['is_title_bout'].eq(2) & bouts[f'is_champion_fighter_{side}'].eq(2)
               & bouts[f'fight_result_fighter_{side}'].eq('W'))
        bouts[f'successful_defense_fighter_{side}'] = won
        for fighter, day in zip(bouts.loc[won, f'fighter_url_fighter_{side}'], bouts.loc[won, 'event_date']):
            defenses.setdefault(fighter, []).append(day)
    reigns['successful_defenses'] = [sum(r.start <= day <= r.end for day in defenses.get(r.fighter_url, ()))
                                      for r in reigns.itertuples()]
    return reigns, bouts


# Function to filter title bouts
def filter_title_bouts(df):
    """Filter rows where the bout is a title fight."""
    return df[df['is_title_bout'] == 2].copy()

# Function to assign champion and contender columns
def assign_champion_contender(title_bouts):
    """Assign champion and contender based on boolean columns, handling vacant belts."""
    def determine_champion(row):
        if row['is_champion_fighter_1'] == 2:
            return row['fighter_1']
        elif row['is_champion_fighter_2'] == 2:
            return row['fighter_2']
        return None  # Vacant belt case

    def determine_contender(row):
        if row['is_champion_fighter_1'] == 2:
            return row['fighter_2']
        elif row['is_champion_fighter_2'] == 2:
            return row['fighter_1']
        return None  # Vacant belt case

    title_bouts['champion'] = title_bouts.apply(determine_champion, axis=1)
    title_bouts['contender'] = title_bouts.apply(determine_contender, axis=1)

    # Handle vacant belts: Both fighters are contenders
    title_bouts.loc[title_bouts['champion'].isnull(), 'champion'] = 'Vacant'
    return title_bouts

# Function to dynamically assign champion and contender stats
def assign_champion_contender_stats(title_bouts):
    """Assign stats dynamically to champion and contender, handling vacant belts."""
    # Champion stats
    title_bouts['champion_age'] = title_bouts.apply(
        lambda row: row['fight_day_age (yrs)_fighter_1'] if row['champion'] == row['fighter_1'] else (
            row['fight_day_age (yrs)_fighter_2'] if row['champion'] == row['fighter_2'] else None), axis=1
    )
    title_bouts['champion_W/L_streak'] = title_bouts.apply(
        lambda row: row['W/L_streak_fighter_1'] if row['champion'] == row['fighter_1'] else (
            row['W/L_streak_fighter_2'] if row['champion'] == row['fighter_2'] else None), axis=1
    )
    title_bouts['champion_result'] = title_bouts.apply(
        lambda row: row['fight_result_fighter_1'] if row['champion'] == row['fighter_1'] else (
            row['fight_result_fighter_2'] if row['champion'] == row['fighter_2'] else None), axis=1
    )

    # Contender stats
    title_bouts['contender_age'] = title_bouts.apply(
        lambda row: row['fight_day_age (yrs)_fighter_2'] if row['contender'] == row['fighter_2'] else (
            row['fight_day_age (yrs)_fighter_1'] if row['contender'] == row['fighter_1'] else None), axis=1
    )
    title_bouts['contender_W/L_streak'] = title_bouts.apply(
        lambda row: row['W/L_streak_fighter_2'] if row['contender'] == row['fighter_2'] else (
            row['W/L_streak_fighter_1'] if row['contender'] == row['fighter_1'] else None), axis=1
    )
    title_bouts['contender_result'] = title_bouts.apply(
        lambda row: row['fight_result_fighter_2'] if row['contender'] == row['fighter_2'] else (
            row['fight_result_fighter_1'] if row['contender'] == row['fighter_1'] else None), axis=1
    )

    # Handle vacant belts: Assign stats for both as contenders
    vacant_mask = title_bouts['champion'] == 'Vacant'
    title_bouts.loc[vacant_mask, 'champion_age'] = None
    title_bouts.loc[vacant_mask, 'champion_W/L_streak'] = None
    title_bouts.loc[vacant_mask, 'champion_result'] = None

    return title_bouts

# Function to select relevant columns
def select_title_bout_columns(title_bouts_dataset):
    """Select columns of interest for title fight analysis."""
    columns_to_keep = [
        'event_name', 'event_date', 'champion', 'contender',
        'champion_age', 'contender_age',
        'champion_W/L_streak', 'contender_W/L_streak',
        'champion_result', 'contender_result'
    ]
    return title_bouts_dataset[columns_to_keep].copy()

# Function to filter vacant title bouts
def filter_vacant_title_bouts(df):
    """Filter rows where the title bout is for a vacant belt."""
    vacant_belts = (df['is_champion_fighter_1'] != 2) & (df['is_champion_fighter_2'] != 2)
    return df[(df['is_title_bout'] == 2) & vacant_belts].copy()

# Function to assign contender_a and contender_b for vacant bouts
def assign_vacant_contenders(vacant_bouts_dataset):
    """Assign fighter_1 and fighter_2 as contender_a and contender_b."""
    vacant_bouts_dataset.rename(columns={
        'fighter_1': 'contender_a',
        'fighter_2': 'contender_b',
        'fight_day_age (yrs)_fighter_1': 'contender_a_age',
        'fight_day_age (yrs)_fighter_2': 'contender_b_age',
        'W/L_streak_fighter_1': 'contender_a_W/L_streak',
        'W/L_streak_fighter_2': 'contender_b_W/L_streak',
        'fight_result_fighter_1': 'contender_a_result',
        'fight_result_fighter_2': 'contender_b_result',
    }, inplace=True)
    return vacant_bouts_dataset

# Function to select relevant columns for vacant title bouts
def select_vacant_columns(vacant_bouts_dataset):
    """Select columns of interest for vacant title bouts."""
    columns_to_keep = [
        'event_name', 'event_date', 'contender_a', 'contender_b',
        'contender_a_age', 'contender_b_age',
        'contender_a_W/L_streak', 'contender_b_W/L_streak',
        'contender_a_result', 'contender_b_result'
    ]
    return vacant_bouts_dataset[columns_to_keep].copy()

# Main function to create both datasets
def create_title_bouts_datasets(df):
    """Create datasets for title bouts and vacant title bouts."""
    # Champion/Contender Dataset
    title_bouts = filter_title_bouts(df)
    title_bouts = assign_champion_contender(title_bouts)
    title_bouts = assign_champion_contender_stats(title_bouts)
    champion_contender_dataset = select_title_bout_columns(title_bouts)

    # Vacant Title Bouts Dataset
    vacant_bouts = filter_vacant_title_bouts(df)
    vacant_bouts = assign_vacant_contenders(vacant_bouts)
    vacant_bouts_dataset = select_vacant_columns(vacant_bouts)

    return champion_contender_dataset, vacant_bouts_dataset


'''3. Functions to Plot Graphs from Fighter Career dataset'''
# Plot differentials columns
def plot_diff(fighter_stats, fighter_name, diff_column='age_diff', title_bouts=True, sort_ascending=True, subtitle=None, **kwargs):
    # Filter for title bouts if title_bouts is True
    if title_bouts:
        data = fighter_stats[fighter_stats['is_title_bout'] > 0]
    else:
        data = fighter_stats

    # Sort strictly by event_date
    data = data.sort_values(by='event_date', ascending=sort_ascending)

    # Create color column based on diff_column
    data['color'] = data[diff_column].apply(lambda x: 'red' if x < 0 else 'blue')

    # Convert event_date to string format to remove time
    data['event_date_str'] = data['event_date'].dt.strftime('%Y-%m-%d')

    # Explicitly set the order for the x-axis to maintain chronological order
    category_order = data['event_date_str'].tolist()

    # Obtain first word from diff_column for labels
    first_word = diff_column.split('_')[0].capitalize()

    # Create the Plotly bar chart
    fig = px.bar(
        data_frame=data,
        x='event_date_str',
        y=diff_column,
        color='color',
        text='opponent',  # Add opponent names as text annotations
        color_discrete_map={'red': 'red', 'blue': 'blue'},
        labels={diff_column: f'{first_word} Difference (Fighter {first_word} - Opponent {first_word})', 'event_date_str': 'Fight Date'},
        title=f"{first_word} Difference in {'Title Bouts' if title_bouts else 'Career'} for {fighter_name}",
        category_orders={'event_date_str': category_order},  # Fix order of the x-axis
        # on hover show opponent_age but shut off 'color'
        hover_data={'opponent_age':True, 'color':False}
    )

    # Customize the layout
    fig.update_traces(textposition='outside', textfont_size=9)
    fig.update_xaxes(
        type='category',  # Enforce categorical axis
        tickvals=category_order,
        ticktext=category_order,  # Use the formatted date as the tick text
        tickangle=45
    )

    # Add subtitle if provided
    if subtitle:
        fig.add_annotation(
            x=0.5,  # Position at the center of the plot
            y=1.05,  # Below the title (adjust y as necessary)
            text=subtitle,
            showarrow=False,
            font=dict(size=16, color="gray"),
            align="center",
            xref="paper",
            yref="paper"
        )

    # Update layout with any additional arguments passed via kwargs (e.g., height, width)
    fig.update_layout(**kwargs)

    # Show the plot
    fig.show()

# Plot cumulative_metric columns
def plot_cumulative_metric_solo(fighter_stats, column='dynamic_sig_strikes_def', title_bouts=False, subtitle=None, avg_med='mean', **kwargs):
    # Filter for title bouts if title_bouts is True
    if title_bouts:
        data = fighter_stats[fighter_stats['is_title_bout'] > 0]
    else:
        data = fighter_stats

    # Sort strictly by event_date
    data = data.sort_values(by='event_date')
    fighter_name = data.loc[0,'fighter']

    # Convert event_date to string format to remove time
    data['event_date_str'] = data['event_date'].dt.strftime('%Y-%m-%d')

    # Generate the graph title
    graph_title = column.replace('_', ' ').title()

    # Create the Plotly line chart
    fig = px.line(
        data_frame=data,
        x='event_date_str',
        y=column,
        text='opponent',  # Add opponent names as text annotations
        title=f"{graph_title} in {'Title Bouts' if title_bouts else 'Career'} for {fighter_name}",
        labels={
            column: f'{column}',
            'event_date_str': 'Fight Date'
        },
        hover_data={
            'age': True,
            'opponent': True,
            'opponent_age': True,
            'event_name': True,
            'event_date_str': True,
            column: True
        }
    )

    # Customize the layout
    fig.update_traces(textposition='top center', textfont_size=9, mode='lines+markers+text')
    fig.update_xaxes(
        type='category',  # Enforce categorical axis
        tickangle=45
    )

    # Add subtitle if provided
    if subtitle:
        fig.add_annotation(
            x=0.5,  # Position at the center of the plot
            y=1.05,  # Below the title (adjust y as necessary)
            text=subtitle,
            showarrow=False,
            font=dict(size=16, color="gray"),
            align="center",
            xref="paper",
            yref="paper"
        )

    # Add dashed line for mean or median if specified
    if avg_med in ['mean', 'median']:
        line_value = data[column].mean() if avg_med == 'mean' else data[column].median()
        fig.add_hline(
            y=line_value,
            line_dash="dash",
            line_color="red",
            annotation_text=f"{avg_med.capitalize()}: {line_value:.2f}",
            annotation_position="top left",
            annotation_font_size=10
        )

    # Update layout with any additional arguments passed via kwargs (e.g., height, width)
    fig.update_layout(**kwargs)

    # Show the plot
    fig.show()


# Plot two cumulative_metrics
def plot_cumulative_metric_combo(fighter_stats, column='dynamic_sig_strikes_def', opponent_column='opponent_dynamic_sig_strikes_acc', title_bouts=False, subtitle=None, **kwargs):
    # Filter for title bouts if title_bouts is True
    if title_bouts:
        data = fighter_stats[fighter_stats['is_title_bout'] > 0]
    else:
        data = fighter_stats

    # Sort strictly by event_date
    data = data.sort_values(by='event_date')
    fighter_name = data.loc[0, 'fighter']

    # Convert event_date to string format to remove time
    data['event_date_str'] = data['event_date'].dt.strftime('%Y-%m-%d')

    last_word = column.split('_')[-1].capitalize()

    # Initialize a Plotly figure
    fig = go.Figure()

    # Add the fighter's metric line
    fig.add_trace(
        go.Scatter(
            x=data['event_date_str'],
            y=data[column],
            mode='lines+markers',
            name=f"{fighter_name}'s {last_word}",
            text=data['opponent'],  # Opponent names as annotations
            hovertemplate=(
                f"<b>Fight Date:</b> {{%{{x}}}}<br>"
                f"<b>{fighter_name}'s {last_word}:</b> {{%{{y}}}}<br>"
                f"<b>Opponent:</b> {{%{{text}}}}<extra></extra>"
            )
        )
    )

    # Add the opponents' metric line
    fig.add_trace(
        go.Scatter(
            x=data['event_date_str'],
            y=data[opponent_column],
            mode='lines+markers',
            name="Opponents' Strike Accuracy",
            line=dict(dash='dash'),  # Dashed line for distinction
            hovertemplate=(
                f"<b>Fight Date:</b> {{%{{x}}}}<br>"
                f"<b>Opponents' Strike Accuracy:</b> {{%{{y:.2f}}}}<extra></extra>"
            )
        )
    )

    # Add title and axis labels
    fig.update_layout(
        title=f"Cumulative Significant Strike {last_word} and Opponents' Accuracy in {'Title Bouts' if title_bouts else 'Career'} for {fighter_name}",
        xaxis_title="Fight Date",
        yaxis_title="Value",
        hovermode='x unified',  # Unified hover mode for clearer comparisons
        yaxis=dict(title="Metric Value"),  # Shared y-axis for both metrics
        **kwargs  # Additional layout customizations
    )

    # Add subtitle if provided
    if subtitle:
        fig.add_annotation(
            x=0.5,  # Position at the center of the plot
            y=1.05,  # Below the title (adjust y as necessary)
            text=subtitle,
            showarrow=False,
            font=dict(size=16, color="gray"),
            align="center",
            xref="paper",
            yref="paper"
        )

    # Show the plot
    fig.show()

# Plot dynamic stats for two fighters
def plot_dynamic_stat_comparison(fighter_stats_1, fighter_stats_2, column='dynamic_sig_strikes_def', subtitle=None, **kwargs):
    """
    Plot the dynamic stats of two fighters over time for comparison.

    Args:
        fighter_stats (DataFrame): The dataset containing fighters' stats.
        fighter_1 (str): Name of the first fighter.
        fighter_2 (str): Name of the second fighter.
        column (str): The dynamic stat column to plot.
        subtitle (str): Optional subtitle for the chart.
        **kwargs: Additional arguments for Plotly layout (e.g., width, height).
    """
    # Filter data for the two fighters
    data_1 = fighter_stats_1.sort_values(by='event_date')
    data_2 = fighter_stats_2.sort_values(by='event_date')

    # Ensure event_date is string for better formatting
    data_1['event_date_str'] = data_1['event_date'].dt.strftime('%Y-%m-%d')
    data_2['event_date_str'] = data_2['event_date'].dt.strftime('%Y-%m-%d')

    # Combine data into a single DataFrame with a column indicating the fighter
    # data_1['warrior'] = fighter_1
    # data_2['warrior'] = fighter_2
    combined_data = pd.concat([data_1, data_2], ignore_index=True)

    # Create the Plotly line chart
    fig = px.line(
        data_frame=combined_data,
        x='event_date_str',
        y=column,
        color='fighter',
        text='opponent',  # Add opponent names as text annotations
        title=f"Comparison of {column.replace('_', ' ').title()} for {data_1.loc[0,'fighter']} and {data_2.loc[0,'fighter']}",
        labels={
            column: column.replace('_', ' ').title(),
            'event_date_str': 'Fight Date',
            'fighter': 'Fighter'
        },
        hover_data={
            'opponent': True,
            'event_name': True,
            'event_date_str': True,
            column: True
        }
    )

    # Customize the layout
    fig.update_traces(textposition='top center', textfont_size=9, mode='lines+markers+text')
    fig.update_xaxes(
        type='category',  # Enforce categorical axis
        tickangle=45
    )

    # Add subtitle if provided
    if subtitle:
        fig.add_annotation(
            x=0.5,  # Position at the center of the plot
            y=1.05,  # Below the title (adjust y as necessary)
            text=subtitle,
            showarrow=False,
            font=dict(size=16, color="gray"),
            align="center",
            xref="paper",
            yref="paper"
        )

     # Update layout with additional arguments
    fig.update_layout(
        xaxis=dict(type='date'),  # Ensure a shared time-based x-axis
        **kwargs
    )

    # Show the plot
    fig.show()

'''4. Functions to ranking by Ude points (career-end rank)'''
def get_latest_ude_points_with_details(df):
    """
    Get each fighter's latest Ude points after their last fight,
    including age and record at that time.
    """
    # Sort the dataframe by event date to ensure the most recent fight is last
    df = df.sort_values(by='event_date')

    # Initialize a dictionary to store the latest Ude points, age, and record for each fighter
    latest_ude_points = {}

    # Loop through each fight and update the latest Ude points, age, and record for each fighter
    for index, row in df.iterrows():
        # For fighter 1
        fighter_1 = row['fighter_1']
        fighter_1_url = row['fighter_url_fighter_1']
        post_fight_ude_1 = row['ude_points_post_fight_fighter_1']
        age_1 = row['fight_day_age (yrs)_fighter_1']
        record_1 = row['post_fight_record_fighter_1_(W-L-D NC)']

        latest_ude_points[fighter_1_url] = {
            'fighter': fighter_1,
            'latest_ude_points': post_fight_ude_1,
            'age': age_1,
            'record': record_1
        }

        # For fighter 2
        fighter_2 = row['fighter_2']
        fighter_2_url = row['fighter_url_fighter_2']
        post_fight_ude_2 = row['ude_points_post_fight_fighter_2']
        age_2 = row['fight_day_age (yrs)_fighter_2']
        record_2 = row['post_fight_record_fighter_2_(W-L-D NC)']

        latest_ude_points[fighter_2_url] = {
            'fighter': fighter_2,
            'latest_ude_points': post_fight_ude_2,
            'age': age_2,
            'record': record_2
        }

    return latest_ude_points

def rank_fighters_by_latest_ude_points(df):
    """
    Rank fighters by their latest Ude points and return as a dataframe.
    """
    # Get the latest Ude points, age, and record for all fighters
    latest_ude_points = get_latest_ude_points_with_details(df)

    # Convert the latest Ude points dictionary into a dataframe
    ude_points_df = pd.DataFrame.from_dict(latest_ude_points, orient='index')

    # Rename the columns for clarity
    ude_points_df.reset_index(inplace=True)
    ude_points_df.rename(columns={'index': 'fighter_url'}, inplace=True)

    # Sort the dataframe by Ude points in descending order
    ude_points_df = ude_points_df.sort_values(by='latest_ude_points', ascending=False).reset_index(drop=True)

    return ude_points_df[['fighter', 'fighter_url', 'age', 'record', 'latest_ude_points']]

'''5. Functions to ranking by Ude points (rank by career peak Ude rating)'''
def rank_fighters_by_peak_ude_points(df):
    df = with_one_name_per_fighter(df)  # group by fighter, not by name string
    # Melt the dataframe to combine fighter_1 and fighter_2 stats into a single 'fighter' column
    fighter_1_data = df[['fighter_1', 'fighter_url_fighter_1','ude_points_post_fight_fighter_1',
                          'fight_day_age (yrs)_fighter_1',
                          'post_fight_record_fighter_1_(W-L-D NC)']].rename(columns={
        'fighter_1': 'fighter', 'fighter_url_fighter_1': 'fighter_url',
        'ude_points_post_fight_fighter_1': 'ude_points_post_fight',
        'fight_day_age (yrs)_fighter_1': 'age_at_peak_ude_points',
        'post_fight_record_fighter_1_(W-L-D NC)': 'post_fight_record'
    })

    fighter_2_data = df[['fighter_2', 'fighter_url_fighter_2','ude_points_post_fight_fighter_2',
                          'fight_day_age (yrs)_fighter_2',
                          'post_fight_record_fighter_2_(W-L-D NC)']].rename(columns={
        'fighter_2': 'fighter', 'fighter_url_fighter_2': 'fighter_url',
        'ude_points_post_fight_fighter_2': 'ude_points_post_fight',
        'fight_day_age (yrs)_fighter_2': 'age_at_peak_ude_points',
        'post_fight_record_fighter_2_(W-L-D NC)': 'post_fight_record'
    })

    # Combine both sets of data
    combined_fighter_data = pd.concat([fighter_1_data, fighter_2_data], axis=0)

    # Find the index of the maximum ude_points_post_fight for each fighter
    max_indices = combined_fighter_data.groupby('fighter')['ude_points_post_fight'].idxmax()

    # Use the max indices to filter the combined data
    fighter_max_ude_points = combined_fighter_data.loc[max_indices]

    # Sort by ude_points_post_fight in descending order to rank fighters
    fighter_max_ude_points_sorted = fighter_max_ude_points.sort_values(by='ude_points_post_fight', ascending=False).drop_duplicates('fighter_url', keep='first').reset_index(drop=True)

    # Add a ranking column
    fighter_max_ude_points_sorted['rank'] = fighter_max_ude_points_sorted['ude_points_post_fight'].rank(method='dense', ascending=False).astype(int)

    # Return relevant columns
    return fighter_max_ude_points_sorted[['fighter', 'fighter_url', 'age_at_peak_ude_points', 'post_fight_record', 'ude_points_post_fight', 'rank']]
 
'''6. Functions to ranking by Ude points (rank by shrunk career points-per-fight rate)'''
def rank_fighters_by_shrunk_ude_rate(df, prior_strength=10.0, min_fights=None):
    """
    Rank fighters by career UDE points earned PER FIGHT, shrunk toward the
    population mean rate via Bayesian shrinkage -- the same pattern used by
    shrunk_win_rate() in ude_points_algorithm.py (there with a strength-5
    prior toward a .500 win rate; here with a strength-10 prior toward the
    population's mean per-fight rate).

    Why this exists: rank_fighters_by_latest_ude_points() and
    rank_fighters_by_peak_ude_points() both rank on a cumulative career sum
    that starts at 500 and never decays or normalizes by fight count. That
    makes total career fight VOLUME alone able to compound a mediocre
    per-fight rate into a high cumulative rank -- e.g. a fighter who fought
    20 times and won 12 (60%) can out-accumulate a fighter who fought 8 times
    and won 7 (87.5%), purely because they had more fights to accumulate
    points in, independent of whether each individual fight was scored
    correctly. This function answers a different, and for a "greatest ever"
    ranking arguably more appropriate, question: how much value did this
    fighter generate ON AVERAGE per fight, with small career sample sizes
    (e.g. a fighter with 3-4 UFC fights) pulled toward the mean rather than
    let a tiny denominator produce an inflated or deflated rate.

    Bayesian shrinkage alone is not sufficient stabilization at very small n:
    a prior_strength strong enough to tame a 3-4 fight outlier also distorts
    everyone else's rate, and even a heavy shrink can leave an extreme-enough
    raw rate (e.g. a career built on stacked title-bout bonuses) ranked far
    higher than a 3-4 fight sample supports -- rank became highly unstable
    under small perturbations of prior_strength in exactly these cases.
    `min_fights` is a separate, direct floor for exactly that failure mode:
    fighters below it are excluded before ranking, rather than relying on
    the prior to argue them out of contention.

    Args:
    - df (pd.DataFrame): The scored fight dataset (post ude_points_algorithm).
      Does not need to be the full dataset -- see career_point_gain note
      below for what passing a filtered subset (e.g. one division) means.
    - prior_strength (float): Bayesian shrinkage prior strength, in
      equivalent number of fights. Default 10.0, consistent with the
      project's existing shrinkage convention.
    - min_fights (int or None): If set, fighters with fewer than this many
      scored fights are excluded before ranking. `rank` is then dense-ranked
      within the qualifying subset only (not the full population), so a
      returned rank of 1 is the best fighter who clears the floor.
      `population_mean_rate` (and therefore `shrunk_rate` for everyone who
      does qualify) is still computed from the FULL, unfiltered population --
      excluding sparse careers from the prior itself would bias the shrinkage
      target for everyone else.

    career_point_gain is the sum of this fighter's own ude_points_diff
    values, summed ONLY over the fights present in `df` -- not a snapshot
    of their career-wide cumulative ledger. For the full, unfiltered
    dataset these are mathematically identical (the ledger IS the running
    sum of every diff from a 500-point start), so this is a no-op for
    rank_fighters_by_shrunk_ude_rate's own direct use (§2a). They diverge
    for a filtered subset, though -- which is exactly what
    rank_fighters_by_shrunk_ude_rate_by_weight_class and
    rank_fighters_by_shrunk_ude_rate_by_gender pass in. A ledger snapshot
    at a fighter's last fight in the filtered subset would still carry
    whatever they earned or lost in fights OUTSIDE it (a different division,
    a fight excluded by the year filter): confirmed this materially
    distorted real results before the fix -- e.g. Frankie Edgar's old LW
    title run was inflating his FW-scoped ranking, and Jose Aldo's mixed BW
    stint was deflating his. Summing directly within `df` fixes this by
    construction: it can only reflect fights actually passed in. See
    canonical_project_state.md section 9b.

    Returns:
    - pd.DataFrame with columns: fighter, fighter_url, age, record, n_fights,
      career_point_gain, raw_rate, shrunk_rate, rank. Sorted descending by
      shrunk_rate.
    """
    # age/record still come from the fighter's last fight WITHIN df -- correct
    # as-is for both the full population and a filtered subset.
    latest_ude_points = get_latest_ude_points_with_details(df)
    ude_points_df = pd.DataFrame.from_dict(latest_ude_points, orient='index')
    ude_points_df.reset_index(inplace=True)
    ude_points_df.rename(columns={'index': 'fighter_url'}, inplace=True)

    # career_point_gain: summed directly from df's own ude_points_diff
    # columns (both sides), not read off the career-wide ledger -- see the
    # docstring above for why this matters for a filtered subset.
    fighter_1_diffs = df[['fighter_url_fighter_1', 'ude_points_diff_fighter_1']].rename(
        columns={'fighter_url_fighter_1': 'fighter_url', 'ude_points_diff_fighter_1': 'diff'})
    fighter_2_diffs = df[['fighter_url_fighter_2', 'ude_points_diff_fighter_2']].rename(
        columns={'fighter_url_fighter_2': 'fighter_url', 'ude_points_diff_fighter_2': 'diff'})
    point_gains = pd.concat([fighter_1_diffs, fighter_2_diffs]).groupby('fighter_url')['diff'].sum()
    point_gains.name = 'career_point_gain'

    ude_points_df = ude_points_df.merge(point_gains, left_on='fighter_url', right_index=True, how='left')

    # Count total scored fights per fighter_url from both sides of the dataset.
    fighter_1_urls = df[['fighter_url_fighter_1']].rename(columns={'fighter_url_fighter_1': 'fighter_url'})
    fighter_2_urls = df[['fighter_url_fighter_2']].rename(columns={'fighter_url_fighter_2': 'fighter_url'})
    fight_counts = pd.concat([fighter_1_urls, fighter_2_urls]).groupby('fighter_url').size()
    fight_counts.name = 'n_fights'

    ude_points_df = ude_points_df.merge(fight_counts, left_on='fighter_url', right_index=True, how='left')

    # Raw (unshrunk) per-fight rate.
    ude_points_df['raw_rate'] = ude_points_df['career_point_gain'] / ude_points_df['n_fights']

    # Bayesian shrinkage toward the population mean rate, weighted by prior_strength
    # equivalent fights -- identical in form to shrunk_win_rate()'s treatment of
    # win rate, just applied to points-per-fight instead of wins-per-fight.
    # Computed over the FULL population, before any min_fights filtering, so
    # the shrinkage target itself isn't biased by which careers get excluded.
    population_mean_rate = ude_points_df['raw_rate'].mean()
    ude_points_df['shrunk_rate'] = (
        (ude_points_df['career_point_gain'] + prior_strength * population_mean_rate)
        / (ude_points_df['n_fights'] + prior_strength)
    )

    if min_fights is not None:
        ude_points_df = ude_points_df[ude_points_df['n_fights'] >= min_fights]

    ude_points_df = ude_points_df.sort_values(by='shrunk_rate', ascending=False).reset_index(drop=True)
    ude_points_df['rank'] = ude_points_df['shrunk_rate'].rank(method='dense', ascending=False).astype(int)

    return ude_points_df[['fighter', 'fighter_url', 'age', 'record', 'n_fights',
                           'career_point_gain', 'raw_rate', 'shrunk_rate', 'rank']]

'''7. Weight-class / era-scoped shrunk-rate ranking'''

def filter_by_weight_class(df, weight_class=None):
    """
    Filter fights to one weight class (a weight_class_cleaned code, e.g.
    'FW', 'LHW'). None returns the full dataframe unchanged.

    Deliberately does NOT also require both fighters to individually clear
    a minimum fight count in this weight class -- an earlier version of
    this did, which drops fights against one-off/passing-through opponents
    entirely, silently undercounting the fighter actually being ranked
    (e.g. a champion's fight against a debuting challenger would vanish
    from the champion's own count). Excluding sparse careers from the
    final ranking is rank_fighters_by_shrunk_ude_rate's own min_fights
    floor's job, applied after scoring on the fighter being ranked, not on
    both sides of every fight up front.
    """
    if weight_class is None:
        return df.copy()
    return df[df['weight_class_cleaned'] == weight_class].copy()


def filter_by_year(df, start_year=None, end_year=None):
    """Filter fights to an event_date year range. Either bound may be omitted."""
    if start_year is None and end_year is None:
        return df.copy()
    event_years = pd.to_datetime(df['event_date']).dt.year
    mask = pd.Series(True, index=df.index)
    if start_year is not None:
        mask &= event_years >= start_year
    if end_year is not None:
        mask &= event_years <= end_year
    return df[mask].copy()


def rank_fighters_by_shrunk_ude_rate_by_weight_class(df, weight_class=None, start_year=None,
                                                      end_year=None, prior_strength=10.0, min_fights=None):
    """
    rank_fighters_by_shrunk_ude_rate(), scoped to one weight class and/or
    event-date year range -- e.g. "who scores best fighting at FW between
    2015 and 2020."

    population_mean_rate (the shrinkage target) is computed from THIS
    filtered population, not the full roster -- deliberately, so a
    featherweight is shrunk toward the featherweight mean rate rather than
    the promotion-wide mean across every division, which would be a much
    less meaningful prior for a division-scoped question.

    Note: UDE ratings are one running per-fighter ledger, not reset per
    weight class -- but rank_fighters_by_shrunk_ude_rate's career_point_gain
    is summed directly from the fights actually passed to it (see that
    function's own docstring), so a fighter's ledger value from OTHER
    divisions does not bleed into their score here. Confirmed this mattered
    in practice, not just in theory: before this was fixed, Frankie Edgar's
    old LW title run was inflating his FW-scoped ranking, and Jose Aldo's
    mixed BW stint was deflating his -- see canonical_project_state.md
    section 9b. What's still NOT accounted for is competition strength -- a dominant run in a
    shallow division-era scores the same as one in a stacked one -- see
    canonical_project_state.md section 6 for that separate, much larger,
    open problem.

    Args: see rank_fighters_by_shrunk_ude_rate. weight_class/start_year/end_year
    are applied as pre-filters before that function runs.
    """
    filtered_df = filter_by_weight_class(df, weight_class)
    filtered_df = filter_by_year(filtered_df, start_year, end_year)
    return rank_fighters_by_shrunk_ude_rate(filtered_df, prior_strength=prior_strength, min_fights=min_fights)


MENS_WEIGHT_CLASSES = ['LW', 'WW', 'MW', 'FW', 'BW', 'LHW', 'HW', 'FLW']
WOMENS_WEIGHT_CLASSES = ['WSW', 'WFLW', 'WBW', 'WFW']


def filter_by_gender(df, gender=None):
    """
    Filter fights to one gender's divisions, by weight_class_cleaned code --
    every women's division code is 'W' + the men's code (e.g. 'BW' vs
    'WBW'), a naming convention already baked in by map_weight_class. None
    returns the full dataframe unchanged.

    'Catch Weight Bout' and 'Open Weight Bout' rows (85 fights in the
    current dataset) aren't attributable to either gender and are excluded
    from BOTH 'M' and 'F', not just the one not requested. A fighter who
    had one of these bouts will show one fewer n_fights here than in an
    unfiltered ranking that includes it.
    """
    if gender is None:
        return df.copy()
    if gender == 'M':
        return df[df['weight_class_cleaned'].isin(MENS_WEIGHT_CLASSES)].copy()
    if gender == 'F':
        return df[df['weight_class_cleaned'].isin(WOMENS_WEIGHT_CLASSES)].copy()
    raise ValueError(f"gender must be 'M', 'F', or None, got {gender!r}")


def rank_fighters_by_shrunk_ude_rate_by_gender(df, gender=None, start_year=None,
                                                end_year=None, prior_strength=10.0, min_fights=None):
    """
    rank_fighters_by_shrunk_ude_rate(), scoped to one gender's divisions
    and/or an event-date year range -- e.g. "who scores best among female
    fighters between 2015 and 2020."

    population_mean_rate (the shrinkage target) is computed from THIS
    filtered population, not the full roster -- same reasoning as
    rank_fighters_by_shrunk_ude_rate_by_weight_class: a female fighter
    should be shrunk toward the female population's own mean rate, not a
    promotion-wide mean dominated by the much larger male fight count.

    Args: see rank_fighters_by_shrunk_ude_rate. gender is 'M', 'F', or None
    (no gender filter); start_year/end_year are applied the same way as in
    the weight-class version.
    """
    filtered_df = filter_by_gender(df, gender)
    filtered_df = filter_by_year(filtered_df, start_year, end_year)
    return rank_fighters_by_shrunk_ude_rate(filtered_df, prior_strength=prior_strength, min_fights=min_fights)


'''8. Fighter active/inactive status'''

FIGHTER_INACTIVE_AFTER_DAYS = 730  # ~2 years since last fight

# The current UFC roster from Wikipedia (roster_from_wikipedia.py, weekly refresh):
# whether a fighter is under contract today, which time since a fight can't tell.
ROSTER_CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ufc_roster.csv')


def load_roster(path=ROSTER_CSV):
    """ufc_roster.csv: fighter_url, name, division, status (current / signed / released /
    retired), status_date, reason, suspended, source_revision_url. fighter_url is blank for
    listed fighters with no UFC fight in the dataset."""
    return pd.read_csv(path, keep_default_na=False, dtype={'suspended': bool})


def on_roster(fighter_urls, roster=None):
    """1 for each fighter_url on the current UFC roster (status current or signed), else 0."""
    roster = load_roster() if roster is None else roster
    signed = set(roster.loc[roster['status'].isin(['current', 'signed']) & (roster['fighter_url'] != ''),
                            'fighter_url'])
    return pd.Series(fighter_urls).isin(signed).astype(int).to_numpy()

def get_latest_fight_info(df):
    """Each fighter's most recent fight: bout, event date, fight URL, weight class."""
    df_sorted = df.sort_values(by='event_date', ascending=False)

    latest_fighter_1 = df_sorted.drop_duplicates(subset=['fighter_url_fighter_1'], keep='first')[
        ['fighter_1', 'fighter_url_fighter_1', 'bout', 'event_date', 'fight_url', 'weight_class_cleaned']
    ].rename(columns={'fighter_1': 'fighter', 'fighter_url_fighter_1': 'fighter_url',
                       'weight_class_cleaned': 'weight_class'})

    latest_fighter_2 = df_sorted.drop_duplicates(subset=['fighter_url_fighter_2'], keep='first')[
        ['fighter_2', 'fighter_url_fighter_2', 'bout', 'event_date', 'fight_url', 'weight_class_cleaned']
    ].rename(columns={'fighter_2': 'fighter', 'fighter_url_fighter_2': 'fighter_url',
                       'weight_class_cleaned': 'weight_class'})

    return pd.concat([latest_fighter_1, latest_fighter_2], ignore_index=True)


def determine_fighter_status(event_date, as_of=None):
    """
    1 (active) if `event_date` is within FIGHTER_INACTIVE_AFTER_DAYS of
    `as_of`, else 0 (inactive).

    `as_of` defaults to datetime.now() -- unlike the temporal discipline
    enforced elsewhere in this project (calibration, scoring), that makes
    the result non-deterministic across runs: the same dataset can return
    a different 'active' flag depending on what day you run it. That's
    intentional here, since "is this fighter still active" is genuinely an
    as-of-today question rather than a historical reconstruction -- but it
    does mean this function's output shouldn't be cached or diffed across
    runs taken on different days. Pass `as_of` explicitly for a
    reproducible/backtested cutoff instead.
    """
    if as_of is None:
        as_of = datetime.now()
    event_date = pd.to_datetime(event_date)
    return 1 if (as_of - event_date).days <= FIGHTER_INACTIVE_AFTER_DAYS else 0


def add_fighter_status(fighter_df, as_of=None):
    """Add an 'active' column based on each row's event_date. See determine_fighter_status."""
    fighter_df = fighter_df.copy()
    fighter_df['active'] = fighter_df['event_date'].apply(lambda d: determine_fighter_status(d, as_of=as_of))
    return fighter_df


def create_fighter_status_dataset(df, as_of=None, roster=None):
    """
    One row per fighter: their most recent fight, whether they're still
    active (fought within FIGHTER_INACTIVE_AFTER_DAYS of `as_of`, default
    today), and whether they're on the current UFC roster (on_roster, from
    ufc_roster.csv -- today only, so it can't answer a past date). Pass `as_of`
    explicitly for a reproducible cutoff -- see determine_fighter_status.
    """
    latest_fight_df = get_latest_fight_info(df)
    final_df = add_fighter_status(latest_fight_df, as_of=as_of)

    final_df = final_df.sort_values(by='event_date', ascending=False).drop_duplicates(
        subset=['fighter_url'], keep='first'
    )
    final_df = final_df.rename(columns={'bout': 'most_recent_bout', 'event_date': 'most_recent_event_date'})

    final_df['on_roster'] = on_roster(final_df['fighter_url'], roster)

    return final_df[['fighter', 'fighter_url', 'weight_class', 'most_recent_bout',
                      'most_recent_event_date', 'fight_url', 'active', 'on_roster']]


'''9. Fighter finishing potency by weight class'''

RATE_SHRINKAGE_PRIOR_STRENGTH = 5.0  # potency: units are WINS (ko_tko_wins / wins)
# Power / durability-adjusted power divide a knockdown count by HEAD STRIKES
# LANDED, not wins -- a prior of 5 there is 5 head strikes against a qualified
# fighter's median of ~200, so it shrinks by ~1% and does nothing: the
# unfiltered top of calculate_striking_power fills with 1-landed-strike
# careers. 200 is ~1 division's worth of head-strike volume and is where
# "never knocked down" starts to be real evidence rather than small-sample
# noise. Re-derive if the head-strike scale of the data shifts materially.
POWER_SHRINKAGE_PRIOR_STRENGTH = 200.0  # units: head strikes landed

def _shrink_rate(count, total, prior_strength, prior_rate):
    """
    Bayesian-shrinkage rate estimate -- same shape as
    ude_points_algorithm.shrunk_win_rate (there: wins/fights shrunk toward
    a .500 prior), generalized here to an arbitrary count/total pair
    (accepts scalars or pandas Series) so a finishing rate can be shrunk
    toward a population baseline instead of a fixed constant.
    """
    return (count + prior_strength * prior_rate) / (total + prior_strength)


def calculate_striking_potency(df, prior_strength=RATE_SHRINKAGE_PRIOR_STRENGTH):
    """
    Per-fighter, per-weight-class KO/TKO finishing rate among their wins
    (ko_tko_wins / wins), shrunk toward that weight class's own population
    finishing rate.

    Deliberately NOT ko_tko_wins / sig_strikes_landed (the original
    formulation) -- that divided a fight-level count (wins) by a
    strike-level count (total significant strikes landed across those
    wins), two incommensurate units. The result rewarded low-volume
    fighters disproportionately: landing only a handful of strikes across
    a few winning fights produces a tiny denominator and an inflated
    ratio, independent of whether the fighter is actually more finish-prone
    than someone with a genuinely larger sample. min-max normalizing that
    ratio afterward made it worse, not better -- see project discussion
    (grappling's equivalent bug produced a 25.0 "potency" from a single
    submission win over just 4 career grappling actions). Shrinking a
    same-units rate toward a population baseline replaces both the ratio
    construction and the normalization step at once.
    """
    df = with_one_name_per_fighter(df)  # group by fighter, not by name string
    wins_1 = df['fight_result_fighter_1'] == 'W'
    wins_2 = df['fight_result_fighter_2'] == 'W'
    # 'details' is the raw scrape's finish-method text, after
    # dataset_processing_pipeline.standardize_columns renames
    # 'finish_details' -> 'details'. An earlier version of this referenced
    # the pre-rename column name ('method_details'), which the current
    # pipeline no longer produces.
    not_injury = ~df['details'].astype(str).str.contains('injury', case=False, na=False)

    striking_1 = (
        df[wins_1 & not_injury]
        .groupby(['fighter_1', 'weight_class_cleaned'])
        .agg(
            sig_strikes_landed=('sig_strikes_landed_fighter_1', 'sum'),
            ko_tko_wins=('method', lambda x: (x == 'KO/TKO').sum()),
            fighter_url=('fighter_url_fighter_1', 'first'),
            wins=('fighter_1', 'count'),
        )
        .reset_index()
        .rename(columns={'fighter_1': 'fighter'})
    )
    striking_2 = (
        df[wins_2 & not_injury]
        .groupby(['fighter_2', 'weight_class_cleaned'])
        .agg(
            sig_strikes_landed=('sig_strikes_landed_fighter_2', 'sum'),
            ko_tko_wins=('method', lambda x: (x == 'KO/TKO').sum()),
            fighter_url=('fighter_url_fighter_2', 'first'),
            wins=('fighter_2', 'count'),
        )
        .reset_index()
        .rename(columns={'fighter_2': 'fighter'})
    )

    striking_data = pd.concat([striking_1, striking_2], ignore_index=True)
    striking_data = striking_data.groupby(['fighter', 'weight_class_cleaned']).agg(
        sig_strikes_landed=('sig_strikes_landed', 'sum'),
        ko_tko_wins=('ko_tko_wins', 'sum'),
        fighter_url=('fighter_url', 'first'),
        wins=('wins', 'sum'),
    ).reset_index()

    # Division-specific baseline: KO rates differ hugely by weight class
    # (heavyweight vs. flyweight), so shrinking everyone toward one global
    # mean would systematically overrate finishers in low-finish divisions
    # and underrate them in high-finish ones.
    division_totals = striking_data.groupby('weight_class_cleaned').agg(
        division_ko=('ko_tko_wins', 'sum'), division_wins=('wins', 'sum')
    ).reset_index()
    division_totals['division_ko_rate'] = (
        division_totals['division_ko'] / division_totals['division_wins'].replace(0, np.nan)
    ).fillna(0.0)
    striking_data = striking_data.merge(
        division_totals[['weight_class_cleaned', 'division_ko_rate']], on='weight_class_cleaned', how='left'
    )

    striking_data['striking_potency'] = _shrink_rate(
        striking_data['ko_tko_wins'], striking_data['wins'], prior_strength, striking_data['division_ko_rate']
    )

    return striking_data[['fighter', 'fighter_url', 'wins', 'weight_class_cleaned',
                           'sig_strikes_landed', 'ko_tko_wins', 'striking_potency']]


def calculate_grappling_potency(df, prior_strength=RATE_SHRINKAGE_PRIOR_STRENGTH):
    """
    Per-fighter, per-weight-class submission finishing rate among their
    wins (submission_wins / wins), shrunk toward that weight class's own
    population submission rate. Same fix as calculate_striking_potency --
    see its docstring for why this replaces the original
    submission_wins / (td_landed + sub_att) formulation.
    """
    df = with_one_name_per_fighter(df)  # group by fighter, not by name string
    wins_1 = df['fight_result_fighter_1'] == 'W'
    wins_2 = df['fight_result_fighter_2'] == 'W'
    not_injury = ~df['details'].astype(str).str.contains('injury', case=False, na=False)

    grappling_1 = (
        df[wins_1 & not_injury]
        .groupby(['fighter_1', 'weight_class_cleaned'])
        .agg(
            sub_att=('sub_att_fighter_1', 'sum'),
            submission_wins=('method', lambda x: (x == 'Submission').sum()),
            td_landed=('td_landed_fighter_1', 'sum'),
            fighter_url=('fighter_url_fighter_1', 'first'),
            wins=('fighter_1', 'count'),
        )
        .reset_index()
        .rename(columns={'fighter_1': 'fighter'})
    )
    grappling_2 = (
        df[wins_2 & not_injury]
        .groupby(['fighter_2', 'weight_class_cleaned'])
        .agg(
            sub_att=('sub_att_fighter_2', 'sum'),
            submission_wins=('method', lambda x: (x == 'Submission').sum()),
            td_landed=('td_landed_fighter_2', 'sum'),
            fighter_url=('fighter_url_fighter_2', 'first'),
            wins=('fighter_2', 'count'),
        )
        .reset_index()
        .rename(columns={'fighter_2': 'fighter'})
    )

    grappling_data = pd.concat([grappling_1, grappling_2], ignore_index=True)
    grappling_data = grappling_data.groupby(['fighter', 'weight_class_cleaned']).agg(
        sub_att=('sub_att', 'sum'),
        submission_wins=('submission_wins', 'sum'),
        td_landed=('td_landed', 'sum'),
        fighter_url=('fighter_url', 'first'),
        wins=('wins', 'sum'),
    ).reset_index()

    division_totals = grappling_data.groupby('weight_class_cleaned').agg(
        division_sub=('submission_wins', 'sum'), division_wins=('wins', 'sum')
    ).reset_index()
    division_totals['division_sub_rate'] = (
        division_totals['division_sub'] / division_totals['division_wins'].replace(0, np.nan)
    ).fillna(0.0)
    grappling_data = grappling_data.merge(
        division_totals[['weight_class_cleaned', 'division_sub_rate']], on='weight_class_cleaned', how='left'
    )

    grappling_data['grappling_potency'] = _shrink_rate(
        grappling_data['submission_wins'], grappling_data['wins'], prior_strength, grappling_data['division_sub_rate']
    )

    return grappling_data[['fighter', 'fighter_url', 'wins', 'weight_class_cleaned',
                            'sub_att', 'submission_wins', 'td_landed', 'grappling_potency']]


def calculate_overall_potency(df, prior_strength=RATE_SHRINKAGE_PRIOR_STRENGTH):
    """
    Combine striking and grappling finishing potency into one
    per-fighter/weight-class score: the geometric mean of both shrunk
    rates.

    Because each input is already a shrunk rate in [0, 1] rather than a raw
    count-ratio, this drops the original version's ad hoc
    volume_weighted_potency() action-count penalty, the min-max
    normalization step, and adjust_potency()'s special-cased 0.7 fallback
    multiplier for a zero-valued side -- all three existed to patch over
    small-sample noise that the shrinkage now absorbs directly, in a way
    consistent with how this project already shrinks small samples
    elsewhere (shrunk_win_rate, rank_fighters_by_shrunk_ude_rate).
    """
    striking_data = calculate_striking_potency(df, prior_strength=prior_strength)
    grappling_data = calculate_grappling_potency(df, prior_strength=prior_strength)

    potency_df = pd.merge(
        striking_data, grappling_data,
        on=['fighter', 'fighter_url', 'weight_class_cleaned'],
        how='outer', suffixes=('_striking', '_grappling'),
    )
    numeric_cols = ['wins_striking', 'wins_grappling', 'sig_strikes_landed', 'ko_tko_wins',
                     'sub_att', 'submission_wins', 'td_landed', 'striking_potency', 'grappling_potency']
    potency_df[numeric_cols] = potency_df[numeric_cols].fillna(0.0)

    # wins_striking and wins_grappling come from the same win-filtered rows
    # (calculate_striking_potency/calculate_grappling_potency both group
    # the exact same (fighter, weight_class) win set), so they're always
    # equal when both are present -- max() here only matters for the
    # edge case where a fighter has wins recorded on one side but the
    # outer merge left the other NaN-turned-0.
    potency_df['wins'] = potency_df[['wins_striking', 'wins_grappling']].max(axis=1).astype(int)
    potency_df['overall_potency'] = np.sqrt(potency_df['striking_potency'] * potency_df['grappling_potency'])

    return potency_df[['fighter', 'fighter_url', 'wins', 'weight_class_cleaned',
                        'sig_strikes_landed', 'ko_tko_wins', 'td_landed', 'sub_att',
                        'submission_wins', 'striking_potency', 'grappling_potency',
                        'overall_potency']]


def get_potency_by_weight_class(potency_ratings, weight_class, min_wins=5):
    """Filter a calculate_overall_potency() result to one weight class, sorted best-first.

    min_wins is a floor on top of the shrinkage in calculate_overall_potency,
    not a replacement for it -- shrinkage pulls a 1-win fighter's rate
    toward the division baseline instead of leaving it at a raw 100%/0%,
    but a 1-win career still isn't a meaningful "most potent" claim on its
    own. Same lesson as rank_fighters_by_shrunk_ude_rate's min_fights floor:
    shrinkage alone isn't sufficient stabilization at very small n.
    """
    weight_class_potency = potency_ratings[potency_ratings['weight_class_cleaned'] == weight_class]
    weight_class_potency = weight_class_potency[weight_class_potency['wins'] >= min_wins]
    return weight_class_potency.sort_values(by='overall_potency', ascending=False).reset_index(drop=True)


'''10. Striking power ("who hits hardest") by weight class'''

def calculate_striking_power(df, prior_strength=POWER_SHRINKAGE_PRIOR_STRENGTH):
    """
    Per-fighter, per-weight-class knockdown rate per head strike landed
    (kd / head_strikes_landed), shrunk toward that weight class's own
    population rate. Answers "who hits hardest," a different question from
    calculate_striking_potency's "who finishes fights":

    Returns one row per (fighter, weight class) with NO volume floor
    applied -- a building block, not a finished ranking. Calling .nlargest()
    on it directly surfaces 1-strike careers and thin pseudo-divisions
    ('Catch Weight Bout', 'Open Weight Bout') whose own baseline is noise;
    use get_power_by_weight_class (min_head_strikes_landed) or filter on
    head_strikes_landed for a usable list.

    - Not win-conditioned. A knockdown the opponent survives -- fight
      continues, maybe even ends in a loss on the scorecards -- still
      demonstrates power exactly as much as one that ends the fight.
      Potency is win-conditioned by design (it's measuring how fights got
      won); power is a property of the strikes themselves and shouldn't be
      restricted to wins only.
    - head_strikes_landed, not sig_strikes_landed or total volume, as the
      denominator. Knockdowns come overwhelmingly from head strikes, not
      leg kicks or body shots -- using total significant strikes would
      dilute a genuinely heavy-handed fighter's rate with strikes that
      were never going to produce a knockdown regardless of power, and
      would inflate a leg-kick-heavy fighter's apparent "power" on an
      unrelated axis (denominator shrinks, ratio rises, nothing about
      hand power changed).

    Excludes NC results (no-contest -- typically DQ'd/overturned
    circumstances unrelated to the striking itself) and injury stoppages
    (details containing 'injury' -- e.g. a leg/knee/eye injury TKO is
    method == 'KO/TKO' in the raw data despite having nothing to do with
    striking power; same exclusion calculate_striking_potency already
    applies, for the same reason). Draws are kept, since a draw still
    reflects real landed strikes and real knockdowns.
    """
    df = with_one_name_per_fighter(df)  # group by fighter, not by name string
    # Reuse ude_points_algorithm.is_no_score_fight (result in {'NC'} OR
    # method in {'DQ','Overturned'}) rather than a bare result == 'NC'
    # check -- the same reason filter_invalid_rematches reuses it. A
    # bare-NC check leaves 23 DQ/Overturned fights (7 with a knockdown) in
    # the power denominators.
    not_no_score = ~df.apply(
        lambda r: is_no_score_fight(r['fight_result_fighter_1'], r['method'])
        or is_no_score_fight(r['fight_result_fighter_2'], r['method']),
        axis=1,
    )
    not_injury = ~df['details'].astype(str).str.contains('injury', case=False, na=False)
    valid = not_no_score & not_injury

    power_1 = (
        df[valid]
        .groupby(['fighter_1', 'weight_class_cleaned'])
        .agg(
            head_strikes_landed=('head_strikes_landed_fighter_1', 'sum'),
            kd=('kd_fighter_1', 'sum'),
            fighter_url=('fighter_url_fighter_1', 'first'),
            fights=('fighter_1', 'count'),
        )
        .reset_index()
        .rename(columns={'fighter_1': 'fighter'})
    )
    power_2 = (
        df[valid]
        .groupby(['fighter_2', 'weight_class_cleaned'])
        .agg(
            head_strikes_landed=('head_strikes_landed_fighter_2', 'sum'),
            kd=('kd_fighter_2', 'sum'),
            fighter_url=('fighter_url_fighter_2', 'first'),
            fights=('fighter_2', 'count'),
        )
        .reset_index()
        .rename(columns={'fighter_2': 'fighter'})
    )

    power_data = pd.concat([power_1, power_2], ignore_index=True)
    power_data = power_data.groupby(['fighter', 'weight_class_cleaned']).agg(
        head_strikes_landed=('head_strikes_landed', 'sum'),
        kd=('kd', 'sum'),
        fighter_url=('fighter_url', 'first'),
        fights=('fights', 'sum'),
    ).reset_index()

    # Division-specific baseline, same reasoning as calculate_striking_potency:
    # heavyweight and flyweight do not knock people down at the same rate
    # per landed head strike, so one global mean would misjudge both.
    division_totals = power_data.groupby('weight_class_cleaned').agg(
        division_kd=('kd', 'sum'), division_head_strikes=('head_strikes_landed', 'sum')
    ).reset_index()
    division_totals['division_kd_rate'] = (
        division_totals['division_kd'] / division_totals['division_head_strikes'].replace(0, np.nan)
    ).fillna(0.0)
    power_data = power_data.merge(
        division_totals[['weight_class_cleaned', 'division_kd_rate']], on='weight_class_cleaned', how='left'
    )

    power_data['striking_power'] = _shrink_rate(
        power_data['kd'], power_data['head_strikes_landed'], prior_strength, power_data['division_kd_rate']
    )

    return power_data[['fighter', 'fighter_url', 'fights', 'weight_class_cleaned',
                        'head_strikes_landed', 'kd', 'striking_power']]


def get_power_by_weight_class(power_ratings, weight_class, min_head_strikes_landed=100):
    """
    Filter a calculate_striking_power() result to one weight class, sorted
    hardest-hitting first.

    min_head_strikes_landed, not min_fights/min_wins, is the floor here --
    the ratio's own denominator is head strikes landed, so that's the
    quantity that needs a minimum sample before the shrunk rate means
    anything, the same logic as get_potency_by_weight_class's min_wins but
    keyed to this metric's actual unit of exposure.
    """
    weight_class_power = power_ratings[power_ratings['weight_class_cleaned'] == weight_class]
    weight_class_power = weight_class_power[weight_class_power['head_strikes_landed'] >= min_head_strikes_landed]
    return weight_class_power.sort_values(by='striking_power', ascending=False).reset_index(drop=True)


'''11. Rematch history and outcomes'''

def find_rematch_pairs(df):
    """All fighter-url pairs (as frozensets) that met at least twice."""
    rematch_fights = df[df['is_rematch'] == 1]
    pairs = set()
    for _, row in rematch_fights.iterrows():
        pairs.add(frozenset([row['fighter_url_fighter_1'], row['fighter_url_fighter_2']]))
    return pairs


def get_all_fights_between_pairs(df, fighter_pairs):
    """Every meeting (not just the rematch itself) for the given fighter-url pairs."""
    pair_series = df[['fighter_url_fighter_1', 'fighter_url_fighter_2']].apply(lambda x: frozenset(x), axis=1)
    fights = df[pair_series.isin(fighter_pairs)]
    return fights.sort_values(by=['fighter_url_fighter_1', 'fighter_url_fighter_2', 'event_date'])


def is_immediate_rematch(fight, df):
    """True if neither fighter had any other fight between their last meeting and this one."""
    fighter1 = fight['fighter_url_fighter_1']
    fighter2 = fight['fighter_url_fighter_2']
    fight_date = fight['event_date']

    pair_series = df[['fighter_url_fighter_1', 'fighter_url_fighter_2']].apply(lambda x: frozenset(x), axis=1)
    previous_fights = df[(pair_series == frozenset([fighter1, fighter2])) & (df['event_date'] < fight_date)]
    if previous_fights.empty:
        return 0

    last_fight_date = previous_fights['event_date'].max()
    f1_intervening = df[(df['event_date'] > last_fight_date) & (df['event_date'] < fight_date) &
                         ((df['fighter_url_fighter_1'] == fighter1) | (df['fighter_url_fighter_2'] == fighter1))]
    f2_intervening = df[(df['event_date'] > last_fight_date) & (df['event_date'] < fight_date) &
                         ((df['fighter_url_fighter_1'] == fighter2) | (df['fighter_url_fighter_2'] == fighter2))]
    return 1 if f1_intervening.empty and f2_intervening.empty else 0


WINNER_DRAW = 'draw'
WINNER_NO_CONTEST = 'no_contest'

def assign_winner(fight):
    """
    (winner_url, winner_name) for one fight, or one of two DISTINCT
    sentinels for a non-decisive result.

    Draw and no-contest are deliberately different sentinels. An earlier
    version of this collapsed both to a single value (effectively None),
    which meant two draws -- or two no-contests -- between the same pair
    would spuriously compare equal in a "did the same fighter win both
    meetings" check downstream (find_same_winner_rematches). Checked
    against the live dataset: no fighter pair currently has 2+ draws
    against each other (61 draws total, zero repeated pairs), so this was
    dormant, not live -- but nothing prevented it from becoming live.
    """
    if fight['fight_result_fighter_1'] == 'W':
        return fight['fighter_url_fighter_1'], fight['fighter_1']
    elif fight['fight_result_fighter_1'] == 'L':
        return fight['fighter_url_fighter_2'], fight['fighter_2']
    elif fight['fight_result_fighter_1'] == 'D':
        return WINNER_DRAW, WINNER_DRAW
    return WINNER_NO_CONTEST, WINNER_NO_CONTEST


def add_fighter_pair_column(df):
    """Creates a fighter_pair column combining fighter_1 and fighter_2 (order-independent)."""
    df = df.copy()
    df['fighter_pair'] = df.apply(lambda x: frozenset([x['fighter_1'], x['fighter_2']]), axis=1)
    return df


def filter_invalid_rematches(df):
    """
    Drops no-score fights from each pair's rematch sequence, and drops
    everything chronologically after the first such fight for that pair --
    a broken sequence can't be trusted to represent a clean rematch history
    from that point on.

    Uses ude_points_algorithm.is_no_score_fight (checks both fight_result
    == 'NC' and method in {'DQ', 'Overturned'}) rather than re-deriving the
    check. An earlier version of this only checked
    method_mapped in ['Overturned', 'Could Not Continue'] -- checked
    against the live dataset, that happens to catch every actual
    no-contest currently present (89/89 NC-result fights have one of
    those two method values), but that's what the raw data happens to
    contain, not something the check itself guaranteed, and it never
    accounted for a 'DQ' method at all.
    """
    filtered_fights = []
    for fighter_pair, group in df.groupby('fighter_pair', group_keys=False):
        group = group.sort_values(by='event_date')
        invalid_indices = set()
        prev_valid = True

        for idx, row in group.iterrows():
            method = row.get('method', row.get('method_mapped'))
            is_invalid = (is_no_score_fight(row['fight_result_fighter_1'], method) or
                          is_no_score_fight(row['fight_result_fighter_2'], method))
            if is_invalid:
                invalid_indices.add(idx)
                prev_valid = False
            elif not prev_valid:
                invalid_indices.add(idx)
            else:
                prev_valid = True

        valid_fights = group.drop(index=invalid_indices)
        if not valid_fights.empty:
            filtered_fights.append(valid_fights)

    if not filtered_fights:
        return df.iloc[0:0]
    return pd.concat(filtered_fights).reset_index(drop=True)


def process_rematch_data(df, exclude_no_contests=False):
    """
    Finds every fighter pair with a rematch and returns all their
    meetings, whether each was an immediate rematch (no intervening fight
    for either fighter), and who won.
    """
    df = with_one_name_per_fighter(df)  # group by fighter, not by name string
    fighter_pairs = find_rematch_pairs(df)
    rematch_fights = get_all_fights_between_pairs(df, fighter_pairs).copy()
    rematch_fights['immediate'] = rematch_fights.apply(lambda x: is_immediate_rematch(x, df), axis=1)
    rematch_fights[['winner', 'winner_name']] = rematch_fights.apply(
        lambda x: pd.Series(assign_winner(x)), axis=1
    )
    rematch_fights = add_fighter_pair_column(rematch_fights)

    if exclude_no_contests:
        rematch_fights = filter_invalid_rematches(rematch_fights)

    return rematch_fights.reset_index(drop=True)


def find_same_winner_rematches(all_rematches):
    """
    Fighter pairs whose first two meetings were won by the same fighter.
    Takes process_rematch_data()'s output as input.

    Deliberately built on top of process_rematch_data's already-correct,
    fully general is_immediate_rematch/winner logic rather than
    re-implementing rematch detection -- an earlier standalone version of
    this question (filter_immediate_fighter_rematches) hardcoded a check
    that a pair's prior fight had is_rematch == 0, which is only correct
    for a first rematch specifically and would silently misfire if reused
    for a second rematch (trilogy) onward. It was never actually called
    with anything but the default here, so that bug was never live, but
    routing through process_rematch_data avoids reintroducing it.

    Draws/no-contests never count as a "same winner" match -- they're
    distinct sentinels (see assign_winner), not a value that can
    spuriously equal itself across two different fights.
    """
    result = []
    for _, group in all_rematches.groupby('fighter_pair'):
        fights = group.sort_values(by='event_date').reset_index(drop=True)
        if len(fights) < 2:
            continue
        first_winner = fights.loc[0, 'winner']
        second_winner = fights.loc[1, 'winner']
        if first_winner in (WINNER_DRAW, WINNER_NO_CONTEST):
            continue
        if first_winner == second_winner:
            result.append(fights.loc[[0, 1]])

    if not result:
        return all_rematches.iloc[0:0]
    return pd.concat(result).reset_index(drop=True)


'''12. Opponent-durability-adjusted striking power'''

STANDING_KO_TKO_EXCLUDE_KEYWORDS = ['injury', 'ground', 'mount', 'guard', 'control', 'bottom', 'fatigue', 'crucifix']

def is_standing_ko_tko(method, details):
    """
    True for a KO/TKO finish landed with both fighters standing --
    excludes ground-based finishes (mount/guard/control/bottom/crucifix)
    and injury stoppages. Isolates standing striking power specifically:
    a ground-and-pound stoppage or a doctor's stoppage says nothing about
    standing punching/kicking power.
    """
    if method != 'KO/TKO':
        return False
    details_lower = str(details).lower()
    return not any(keyword in details_lower for keyword in STANDING_KO_TKO_EXCLUDE_KEYWORDS)


# In equivalent standing strikes absorbed. At 15 the multiplier saturated
# almost immediately: for the ~72% of fighter-fights whose opponent had no
# prior standing-KO loss the formula reduces to 1 + absorbed/prior, so it
# hit the 2.0 ceiling after just 15 absorbed strikes (median opponent
# history is ~90), and the division baseline cancelled out of that branch
# entirely -- ~63% of observations pinned at a bound. 300 is ~3x the median
# opponent history: the ceiling now needs a genuinely long clean record,
# ~11% of observations pin, and the division baseline drives the result for
# the majority of fights rather than a quarter of them.
DURABILITY_SHRINKAGE_PRIOR_STRENGTH = 300.0
DURABILITY_MIN_MULTIPLIER = 0.5
DURABILITY_MAX_MULTIPLIER = 2.0
DURABILITY_MIN_DIVISION_OBSERVATIONS = 3000  # in standing strikes absorbed, before falling back to the dataset-wide rate

def add_opponent_durability_multiplier(df, prior_strength=DURABILITY_SHRINKAGE_PRIOR_STRENGTH):
    """
    Adds opponent_durability_multiplier_fighter_1/_fighter_2: a bounded
    multiplier reflecting how durable each side's OPPONENT had been
    (standing KO/TKO losses per standing significant strike absorbed),
    computed from the opponent's fight history strictly BEFORE this fight.
    >1.0 rewards a finish over a historically durable opponent; <1.0
    discounts one over a historically fragile opponent; 1.0 is neutral.

    Fixes two failures found in the notebook version this was adapted
    from, both confirmed against the live dataset before fixing:
    - 56.6% of fighter-fight observations had a raw opponent vulnerability
      of exactly 0 (opponent had never been finished standing before) --
      the original divided by a hardcoded, uncalibrated 0.0005 there, an
      unbounded up-to-2000x multiplier hitting the MAJORITY of the
      dataset, not a rare edge case.
    - 15.4% had a raw opponent vulnerability of NaN (opponent had zero
      cumulative standing-strikes-absorbed history yet) -- silently
      propagated to NaN through the division instead of a neutral
      fallback. Same bug class as the _age_multiplier NaN issue already
      found and fixed in ude_points_algorithm.py.

    Both are replaced with Bayesian shrinkage toward the population's own
    standing KO/TKO-loss rate (the same _shrink_rate machinery used by
    calculate_striking_power/calculate_striking_potency): zero or absent
    history shrinks cleanly to the population baseline (multiplier 1.0),
    not to an arbitrary constant or NaN. The resulting ratio is bounded to
    [DURABILITY_MIN_MULTIPLIER, DURABILITY_MAX_MULTIPLIER], matching how
    every other multiplier in this project (age_adjustment,
    opponent_quality_multiplier) is bounded rather than left unbounded.

    Baseline is scoped to the CURRENT FIGHT's weight class, not one
    dataset-wide number -- checked directly against the live dataset: the
    standing KO/TKO-loss rate per strike absorbed spans an ~8x range
    across divisions (HW ~0.64% vs. WSW ~0.08%), against which a single
    global baseline (~0.33%) is badly miscalibrated in a predictable
    direction for almost every division -- systematically too low for
    heavier weight classes (pushing multipliers toward the ceiling) and
    too high for lighter ones (pushing them toward the floor).

    prior_strength matters as much as the baseline scoping. When the
    opponent has no prior standing-KO loss (~72% of fighter-fights) the
    shrunk rate is prior_strength*baseline / (absorbed + prior_strength)
    and raw = baseline / shrunk = (absorbed + prior_strength) /
    prior_strength -- the baseline cancels, and the multiplier is a plain
    ramp that hits the 2.0 ceiling once absorbed >= prior_strength. At the
    old prior_strength=15 that fired for almost everyone (~63% of all
    observations pinned at a bound) and the division baseline was doing
    nothing for three-quarters of the data. DURABILITY_SHRINKAGE_PRIOR_STRENGTH
    is now 300 (~3x the ~90-strike median opponent history): ~11% pin, the
    ceiling requires a genuinely long clean record, and the division
    baseline drives the result for the majority of fights.

    Each fighter's own cumulative absorbed-strikes/losses STATE is still
    tracked globally per fighter_url, not reset per weight class --
    consistent with how every other dynamic_* running-state column in
    this project works (dynamic_td_accuracy, career_sig_strikes_landed,
    etc.), and because a fighter's underlying durability doesn't plausibly
    reset when they change divisions; only the yardstick it's judged
    against should be division-specific, not the history itself. A
    division with too little absorbed-strike volume to trust its own rate
    (< DURABILITY_MIN_DIVISION_OBSERVATIONS) falls back to the dataset-wide
    rate instead -- the same "insufficient prior history -> broader
    fallback" pattern _build_temporal_calibration_cache already uses for
    age/method calibration.
    """
    # fight_url tiebreaks same-date rows (pandas' sort is not stable) -- the
    # cumulative-state loop below is a chronological state machine and must
    # process a fighter's same-day bouts in a fixed order; see
    # data_integrity_and_invariants.md.
    d = df.sort_values(by=['event_date', 'fight_url']).copy()
    d['event_date'] = pd.to_datetime(d['event_date'])

    # str(details) turns a NaN details value into the literal string 'nan',
    # which matches none of the exclude keywords -- a KO/TKO row with
    # missing details defaults to counting as standing rather than raising
    # or silently becoming NaN. KO/TKO rows essentially always have
    # non-null details in practice, so this default rarely if ever fires.
    d['_standing_ko_tko'] = d.apply(lambda r: is_standing_ko_tko(r['method'], r['details']), axis=1)

    long = pd.DataFrame({
        'weight_class': pd.concat([d['weight_class_cleaned'], d['weight_class_cleaned']], ignore_index=True),
        'absorbed': pd.concat([d['standing_sig_strikes_landed_fighter_1'].fillna(0),
                                d['standing_sig_strikes_landed_fighter_2'].fillna(0)], ignore_index=True),
        'loss': pd.concat([(d['_standing_ko_tko'] & (d['fight_result_fighter_1'] == 'L')).astype(float),
                            (d['_standing_ko_tko'] & (d['fight_result_fighter_2'] == 'L')).astype(float)],
                           ignore_index=True),
    })
    global_absorbed = long['absorbed'].sum()
    global_baseline = long['loss'].sum() / global_absorbed if global_absorbed > 0 else 0.0

    by_wc = long.groupby('weight_class').agg(absorbed=('absorbed', 'sum'), loss=('loss', 'sum'))
    by_wc['rate'] = np.where(
        by_wc['absorbed'] >= DURABILITY_MIN_DIVISION_OBSERVATIONS,
        by_wc['loss'] / by_wc['absorbed'].replace(0, np.nan),
        global_baseline,
    )
    baseline_by_weight_class = by_wc['rate'].fillna(global_baseline).to_dict()

    cumulative = {}  # fighter_url -> {'absorbed': float, 'losses': float}

    def _get_state(url):
        return cumulative.setdefault(url, {'absorbed': 0.0, 'losses': 0.0})

    def _multiplier_for(url, baseline):
        state = _get_state(url)
        shrunk = _shrink_rate(state['losses'], state['absorbed'], prior_strength, baseline)
        raw = baseline / shrunk if shrunk > 0 else 1.0
        return max(DURABILITY_MIN_MULTIPLIER, min(DURABILITY_MAX_MULTIPLIER, raw))

    mult_1, mult_2 = [], []
    for _, row in d.iterrows():
        fighter_1_url = row['fighter_url_fighter_1']
        fighter_2_url = row['fighter_url_fighter_2']
        baseline = baseline_by_weight_class.get(row['weight_class_cleaned'], global_baseline)

        # Snapshot BOTH sides' pre-fight multipliers before updating either
        # side's cumulative state -- fighter_1 and fighter_2 are opponents
        # within the same fight, so neither side's performance in THIS
        # fight may leak into the other side's opponent-durability reading.
        mult_1.append(_multiplier_for(fighter_2_url, baseline))
        mult_2.append(_multiplier_for(fighter_1_url, baseline))

        is_standing_finish = row['_standing_ko_tko']
        absorbed_1 = row.get('standing_sig_strikes_landed_fighter_2', 0) or 0
        absorbed_2 = row.get('standing_sig_strikes_landed_fighter_1', 0) or 0
        loss_1 = 1.0 if (is_standing_finish and row['fight_result_fighter_1'] == 'L') else 0.0
        loss_2 = 1.0 if (is_standing_finish and row['fight_result_fighter_2'] == 'L') else 0.0

        s1 = _get_state(fighter_1_url)
        s1['absorbed'] += absorbed_1
        s1['losses'] += loss_1
        s2 = _get_state(fighter_2_url)
        s2['absorbed'] += absorbed_2
        s2['losses'] += loss_2

    d['opponent_durability_multiplier_fighter_1'] = mult_1
    d['opponent_durability_multiplier_fighter_2'] = mult_2
    d = d.drop(columns=['_standing_ko_tko'])
    return d.sort_values(by=['event_date', 'fight_url'], ascending=[False, True]).reset_index(drop=True)


def calculate_durability_adjusted_power(df, prior_strength_kd=POWER_SHRINKAGE_PRIOR_STRENGTH,
                                         prior_strength_durability=DURABILITY_SHRINKAGE_PRIOR_STRENGTH):
    """
    calculate_striking_power(), reweighted so a knockdown scored against a
    historically durable opponent counts for more than one scored against
    a historically fragile opponent. See add_opponent_durability_multiplier.

    Same "building block, apply a volume floor before ranking" caveat as
    calculate_striking_power -- use get_durability_adjusted_power_by_weight_class.
    """
    df = with_one_name_per_fighter(df)  # group by fighter, not by name string
    d = add_opponent_durability_multiplier(df, prior_strength=prior_strength_durability)
    not_no_score = ~d.apply(
        lambda r: is_no_score_fight(r['fight_result_fighter_1'], r['method'])
        or is_no_score_fight(r['fight_result_fighter_2'], r['method']),
        axis=1,
    )
    not_injury = ~d['details'].astype(str).str.contains('injury', case=False, na=False)
    valid = not_no_score & not_injury

    def side(fighter_col, opponent_col, multiplier_col):
        weighted_kd_col = f'_weighted_kd_{fighter_col}'
        subset = d[valid].copy()
        subset[weighted_kd_col] = subset[f'kd_{fighter_col}'] * subset[multiplier_col]
        return (
            subset
            .groupby([fighter_col, 'weight_class_cleaned'])
            .agg(
                head_strikes_landed=(f'head_strikes_landed_{fighter_col}', 'sum'),
                weighted_kd=(weighted_kd_col, 'sum'),
                fighter_url=(f'fighter_url_{fighter_col}', 'first'),
                fights=(fighter_col, 'count'),
            )
            .reset_index()
            .rename(columns={fighter_col: 'fighter'})
        )

    side_1 = side('fighter_1', 'fighter_2', 'opponent_durability_multiplier_fighter_1')
    side_2 = side('fighter_2', 'fighter_1', 'opponent_durability_multiplier_fighter_2')

    data = pd.concat([side_1, side_2], ignore_index=True)
    data = data.groupby(['fighter', 'weight_class_cleaned']).agg(
        head_strikes_landed=('head_strikes_landed', 'sum'),
        weighted_kd=('weighted_kd', 'sum'),
        fighter_url=('fighter_url', 'first'),
        fights=('fights', 'sum'),
    ).reset_index()

    division_totals = data.groupby('weight_class_cleaned').agg(
        division_weighted_kd=('weighted_kd', 'sum'), division_hs=('head_strikes_landed', 'sum')
    ).reset_index()
    division_totals['division_rate'] = (
        division_totals['division_weighted_kd'] / division_totals['division_hs'].replace(0, np.nan)
    ).fillna(0.0)
    data = data.merge(division_totals[['weight_class_cleaned', 'division_rate']], on='weight_class_cleaned', how='left')

    data['durability_adjusted_power'] = _shrink_rate(
        data['weighted_kd'], data['head_strikes_landed'], prior_strength_kd, data['division_rate']
    )
    return data[['fighter', 'fighter_url', 'fights', 'weight_class_cleaned',
                 'head_strikes_landed', 'weighted_kd', 'durability_adjusted_power']]


def get_durability_adjusted_power_by_weight_class(power_ratings, weight_class, min_head_strikes_landed=100):
    """Filter a calculate_durability_adjusted_power() result to one weight class, sorted best-first."""
    weight_class_power = power_ratings[power_ratings['weight_class_cleaned'] == weight_class]
    weight_class_power = weight_class_power[weight_class_power['head_strikes_landed'] >= min_head_strikes_landed]
    return weight_class_power.sort_values(by='durability_adjusted_power', ascending=False).reset_index(drop=True)


'''13. Fighter profile & opponent-similarity matching'''

# Physical and style similarity are kept as SEPARATE comparisons, not
# blended into one score -- a fighter can be a close physical match for a
# future opponent while fighting a completely different style, or vice
# versa, and blending both into one number hides which kind of similarity
# is actually driving the result. Consistent with this project's existing
# principle of not collapsing distinct signals into one opaque composite
# (see canonical_project_state.md's "non-redundant signals" design goal).
PHYSICAL_SIMILARITY_COLUMNS = ['age', 'Height (m)', 'Reach (in)']

# Style columns grouped into named axes rather than one flat list, so
# calculate_style_similarity can report "similar in power, different in
# grappling" instead of collapsing everything into one total_difference --
# see calculate_similarity_differences' axis_map docs for why this was
# needed once the column count grew past the original 6. STYLE_SIMILARITY_COLUMNS
# below is derived from this (kept for any code that wants the flat list --
# generate_fighter_profile, in particular, doesn't care about grouping).
#
# Placement reasoning, since a few columns could plausibly sit in more than
# one axis:
# - ground_strikes_accuracy/defence sit in grappling_control_and_finishing,
#   not striking_placement -- "what a fighter does once it's on the ground"
#   (takedown entries, control, ground strikes, submissions) is one story,
#   and ground-strike OUTPUT specifically is what separates a real
#   ground-and-pound fighter (Khabib, Jailton Almeida: high control time
#   AND high ground-strike accuracy/output) from a wrestler who controls
#   but doesn't strike much once there ("just holds on": high control time,
#   low ground-strike accuracy/output). Control-time alone can't make that
#   distinction; putting ground-strike quality in the same axis as
#   control-time and sub-attempt-rate is what lets it.
# - clinch_strikes_accuracy/defence and distance_strikes_accuracy/defence
#   sit in striking_placement alongside body/leg -- both are "where
#   and how well do they land while free to strike" (clinch entries mostly
#   feed exchanges, not extended control, unlike ground), grouped with
#   target-mix rather than with the grappling axis.
# - head_strikes_accuracy/defence are left out. Most head strikes are thrown
#   at distance, so head and distance accuracy/defence largely measure the
#   same thing (r=0.68 / 0.73 across fighters with 10+ fights); keeping both
#   double-counts it. Head goes rather than distance because the axes are
#   organised by POSITION (distance/clinch/ground usage in phase_preference,
#   ground accuracy in grappling), so accuracy and usage then describe the
#   same positions. assess_defensive_vulnerability drops head for the same
#   reason.
# - Position USAGE (share/rate of ground vs. clinch vs. distance) is a
#   separate axis (phase_preference) from position ACCURACY -- "how much
#   they live there" and "how good they are there" are different questions
#   (see add_dynamic_strike_position_share's docstring), so a fighter can
#   be similar on one and not the other.
STYLE_SIMILARITY_AXES = {
    'power': [
        'dynamic_kd_rate',
    ],
    'output_pace': [
        'dynamic_sig_strikes_attempt_rate', 'dynamic_td_attempt_rate',
    ],
    'striking_placement': [
        'dynamic_body_strikes_accuracy', 'dynamic_body_strikes_defence',
        'dynamic_leg_strikes_accuracy', 'dynamic_leg_strikes_defence',
        'dynamic_clinch_strikes_accuracy', 'dynamic_clinch_strikes_defence',
        'dynamic_distance_strikes_accuracy', 'dynamic_distance_strikes_defence',
    ],
    'phase_preference': [
        'dynamic_ground_strikes_share', 'dynamic_clinch_strikes_share', 'dynamic_distance_strikes_share',
        'dynamic_ground_strikes_attempt_rate', 'dynamic_clinch_strikes_attempt_rate',
        'dynamic_distance_strikes_attempt_rate',
    ],
    'grappling_control_and_finishing': [
        'dynamic_td_accuracy', 'dynamic_td_defence',
        'dynamic_ctrl_time_share', 'dynamic_sub_att_rate',
        'dynamic_ground_strikes_accuracy', 'dynamic_ground_strikes_defence',
        # Rate of output PER MINUTE OF CONTROL, not per minute of total
        # fight time (dynamic_ground_strikes_attempt_rate/dynamic_sub_att_rate
        # above already cover the latter) -- "how busy once he actually has
        # someone controlled" is a different question from "how much
        # output relative to the whole fight," and the two can disagree:
        # Khabib (fighter_url=032cc3922d871c7f) and Almeida
        # (fighter_url=41e83a89929d1327) have close total-fight-time ground
        # rates (2.96 vs. 2.34) despite Almeida's much higher ground SHARE
        # (0.64 vs. 0.36), but Khabib's ground-strikes-per-control-minute
        # (4.94) is ~47% higher than Almeida's (3.35) -- a real busier-once-on-top
        # vs. holds-longer-and-works-patiently distinction neither share
        # nor the total-time rate surfaces on its own. See
        # add_dynamic_control_minute_rate's docstring for the caveat: the
        # numerator isn't strictly "while in control" (a strike/attempt
        # can happen from the bottom or mid-scramble).
        'dynamic_ground_strikes_per_control_minute', 'dynamic_sub_attempts_per_control_minute',
    ],
}
STYLE_SIMILARITY_COLUMNS = [col for cols in STYLE_SIMILARITY_AXES.values() for col in cols]

# The pipeline functions that build every STYLE_SIMILARITY_COLUMNS value.
# Each one walks a df in chronological order and, for every row, writes the
# fighter's state ENTERING that fight before adding the fight's own stats.
_STYLE_STATE_BUILDERS = [
    'add_dynamic_strike_accuracy', 'add_dynamic_strike_defence',
    'add_dynamic_strike_position_share', 'add_dynamic_kd_rate',
    'add_dynamic_control_minute_rate', 'add_dynamic_td_accuracy',
    'add_dynamic_td_defence', 'add_dynamic_attempt_rate',
]


def _style_state_after_last_fight(df, fighter_url):
    """
    {column: value} for every STYLE_SIMILARITY_COLUMNS column: the fighter's
    cumulative state AFTER their last fight in df -- what the pipeline would
    write on their next fight's row.

    How: take only this fighter's rows, add one placeholder fight dated after
    the last one, and run the pipeline's own dynamic_* builders over it. The
    placeholder's values are the answer. The builders' per-fighter state
    depends only on that fighter's own rows and fixed constants, so running
    them on this small slice gives the same numbers as the full pipeline run.
    Reuses the pipeline code instead of re-implementing it.
    """
    import ude_points_feature_engineering_pipeline as pipeline

    own = df[(df['fighter_url_fighter_1'] == fighter_url) | (df['fighter_url_fighter_2'] == fighter_url)]
    # Same order the pipeline uses (see its run function).
    own = own.sort_values(['event_date', 'fight_url'], kind='stable')
    own = own.drop(columns=[c for c in own.columns if c.startswith('dynamic_')])

    # The placeholder's own fight stats are never used: each builder reads
    # the state before adding a row's stats, and nothing comes after it.
    placeholder = own.iloc[[-1]].copy()
    placeholder['fighter_url_fighter_1'] = fighter_url
    placeholder['fighter_url_fighter_2'] = '__placeholder_opponent__'
    placeholder['event_date'] = pd.to_datetime(placeholder['event_date']) + pd.Timedelta(days=1)
    placeholder['fight_url'] = '__placeholder_fight__'
    rebuilt = pd.concat([own, placeholder], ignore_index=True)

    for builder in _STYLE_STATE_BUILDERS:
        rebuilt = getattr(pipeline, builder)(rebuilt)

    last = rebuilt.iloc[-1]
    return {col: last[f'{col}_fighter_1'] for col in STYLE_SIMILARITY_COLUMNS}


def generate_fighter_profile(df, fighter_name, as_of=None):
    """
    One-row physical + style profile for a fighter: their age, height,
    reach, stance, and their cumulative dynamic_* style state AFTER their
    most recent fight in df -- i.e. what they carry into their next fight.
    fighter_name may be any name the fighter has used, or their
    fighter_url / its id (see resolve_fighter_url); 'fighter' in the output
    is the name from their most recent fight.

    as_of: if set, the profile is built only from fights strictly before
    this date -- required for any retrospective/backtest call, where the
    fighter's chronologically last row in the full df is AFTER the matchup
    being analysed and its dynamic_* snapshot has absorbed later results.
    None (default) uses the latest fight in df, correct for a genuinely
    upcoming fight.

    A notebook this was adapted from stated an intent to compare fighters
    on "age, height, reach, stance" but never actually captured age
    anywhere in the profile, and stance wasn't reachable at all: the raw
    fighter-bio scrape has a STANCE field, but
    dataset_processing_pipeline.run_etl_pipeline's bio_cols list didn't
    carry it into the merged fight dataset. Both gaps are closed now --
    process_fighter_bio exposes the raw STANCE field as 'Stance' (Title
    Case, matching 'Height (m)'/'Weight (lbs)'/'Reach (in)''s naming
    rather than the all-caps raw scrape column), it was added to bio_cols,
    and the dataset regenerated (see
    latest_fights_up_to_islam_garry_with_ude_points_calculated_v2_6_with_stance.csv,
    validated bit-identical to v2_6.csv on every other column).

    Stance is included here as a plain field, not folded into
    PHYSICAL_SIMILARITY_COLUMNS -- it's categorical (Orthodox/Southpaw/
    Switch/...), not a subtractable numeric quantity, so
    calculate_similarity_differences surfaces it as a separate
    match/mismatch flag rather than blending it into total_difference.

    The dynamic_* values INCLUDE the most recent fight. The stored
    dynamic_* columns on a fight row are pre-fight snapshots (the state
    entering that fight), so reading them off the latest row would drop
    that fight's results. The profile instead rebuilds the state after it
    (_style_state_after_last_fight). With as_of set, this equals the stored
    dynamic_* values on the fighter's first row on or after as_of. Age is
    still the age on the day of the most recent fight, not today's age.
    df without a Stance column (e.g. plain v2_6.csv) still works; the
    profile's 'Stance' value is just None in that case.

    Two extra diagnostic fields, *_max_fight_share, flag when a
    per-control-minute rate's cumulative numerator is dominated by a
    single fight rather than built up across a career -- shrinkage
    (add_dynamic_control_minute_rate) already protects against a THIN
    total exposure, but not against exposure that's real in aggregate yet
    concentrated in one outlier bout. Found for real: Petr Yan's
    (fighter_url=d661ce4da776fc20) profile as_of='2025-12-06' -- entering
    his fight vs. Merab Dvalishvili (fight_url=4a0db214d9721d6e) -- has
    dynamic_ground_strikes_per_control_minute=4.752, a plausible-looking
    rate, but 97 of the 235 ground strikes behind it (41%) came from one
    fight, his 2020-07-11 TKO of Jose Aldo (fight_url=0f9be7ac405772f8):
    ground_strikes_per_control_minute_max_fight_share=0.413. A downstream
    consumer can then judge whether the rate reflects a sustained pattern
    or one outlier performance.

    NaN below MAX_FIGHT_SHARE_MIN_EVENTS=5 total career events of that
    type -- below that, the share isn't measuring concentration at all,
    it's arithmetic (a total of 1 forces share=1.0; a total of 2 forces
    share>=0.5). Across the 2,570 fighters' career totals, sub_att is the
    case this matters for: median total 1, and 81.7% (2,099) have fewer
    than 5, so sub_attempts_per_control_minute_max_fight_share is NaN for
    most of the roster by design -- sub attempts are too rare to say which
    fight dominated them. ground_strikes_attempted doesn't have this
    problem (median 21; 28.1% fall below 5).
    """
    # Resolve the name on the FULL df: before as_of the fighter may have
    # fought under a different name (see resolve_fighter_url).
    fighter = resolve_fighter_url(df, fighter_name) or fighter_name
    if as_of is not None:
        df = df[pd.to_datetime(df['event_date']) < pd.to_datetime(as_of)]

    career = create_fighter_career_dataset(df, fighter)
    if career.empty:
        raise ValueError(f"No fights found for fighter '{fighter_name}'"
                         + (f" before {pd.to_datetime(as_of).date()}" if as_of is not None else ""))

    career = career.sort_values(by='event_date', ascending=False)
    latest = career.iloc[0]
    profile = {'fighter': latest['fighter'], 'fighter_url': latest['fighter_url'],
               'Stance': latest.get('Stance'),
               # The division this fight is/was actually in -- used by
               # calculate_similarity_differences to scale comparisons
               # against this division's own population rather than a
               # per-call min-max over a handful of candidates (see its
               # docstring). Not part of PHYSICAL/STYLE_SIMILARITY_COLUMNS:
               # it's the scaling CONTEXT, not a compared dimension itself.
               'weight_class_cleaned': latest.get('weight_class_cleaned'),
               # The date of the last fight included in this profile. Keys
               # this fighter's exposure lookup in
               # calculate_similarity_differences' evidence_weighting, which
               # reads the cumulative exposure THROUGH this date.
               'profile_event_date': latest.get('event_date')}
    for col in PHYSICAL_SIMILARITY_COLUMNS:
        profile[col] = latest.get(col)
    profile.update(_style_state_after_last_fight(df, latest['fighter_url']))

    MAX_FIGHT_SHARE_MIN_EVENTS = 5
    for numerator_col, out_col in [
        ('ground_strikes_attempted', 'ground_strikes_per_control_minute_max_fight_share'),
        ('sub_att', 'sub_attempts_per_control_minute_max_fight_share'),
    ]:
        total = career[numerator_col].sum()
        profile[out_col] = (round(career[numerator_col].max() / total, 3)
                             if total >= MAX_FIGHT_SHARE_MIN_EVENTS else np.nan)

    return pd.DataFrame([profile])


def _stance_match_label(future_stance, past_stance):
    """'same'/'different'/'unknown' -- 'unknown' (not a false 'different')
    when either side's stance is missing, since Stance coverage in the
    current dataset is ~98%, not 100%, and a missing value is not evidence
    of a mismatch."""
    if pd.isna(future_stance) or pd.isna(past_stance):
        return 'unknown'
    return 'same' if future_stance == past_stance else 'different'


# age's raw source is 'fight_day_age (yrs)_fighter_1'/'_2' (same special
# case extract_fighter_details_programmatically already carries) -- every
# other comparison column's own name already matches its _fighter_1/_2
# source column exactly.
_SIMILARITY_RAW_COLUMN_NAME = {'age': 'fight_day_age (yrs)'}

MIN_DIVISION_OBSERVATIONS_FOR_SCALING = 300


def _build_population_long_table(df, columns):
    """
    One row per fighter per fight (both sides melted together), carrying
    weight_class_cleaned and each of `columns`' raw value for that side --
    the population calculate_similarity_differences scales comparisons
    against. Deliberately NOT a call to create_fighter_career_dataset:
    that function builds one named fighter's career, row-wise via
    .apply(), which is the right shape for a single fighter's history but
    the wrong one here -- this needs every fighter's fights at once, and
    row-wise apply across the whole roster for a stat that's recomputed
    per similarity call would be needlessly slow. Kept as a small,
    separate vectorized melt instead.
    """
    frames = []
    for side in ('fighter_1', 'fighter_2'):
        src_cols = [f"{_SIMILARITY_RAW_COLUMN_NAME.get(c, c)}_{side}" for c in columns]
        sub = df[['weight_class_cleaned'] + src_cols].copy()
        sub.columns = ['weight_class_cleaned'] + list(columns)
        frames.append(sub)
    return pd.concat(frames, ignore_index=True)


def _median_mad_scale(series):
    """Median and a normal-equivalent robust scale (1.4826 * MAD) for one
    column's non-null values. Returns (median, scale, n) with scale=NaN if
    there's no data or the column is degenerate (every value identical)."""
    s = series.dropna()
    if len(s) == 0:
        return np.nan, np.nan, 0
    med = s.median()
    mad = (s - med).abs().median() * 1.4826
    return med, (mad if mad > 0 else np.nan), len(s)


def _compute_robust_scale_reference(df, columns, weight_class=None,
                                     min_division_observations=MIN_DIVISION_OBSERVATIONS_FOR_SCALING):
    """
    {column: scale} for calculate_similarity_differences -- scale is
    1.4826 * MAD (median absolute deviation), the standard factor that
    makes MAD comparable to a normal distribution's standard deviation, so
    every column ends up on the same "spread units from center" footing
    regardless of its shape.

    Why robust (median/MAD), not a plain mean/SD z-score: checked skew and
    outlier rate across all 28 comparison columns before deciding, rather
    than guessing. Physical columns are clean (age/height/reach: |skew| <
    0.3, <1% outliers by the 1.5xIQR rule) but most style columns are not
    -- dynamic_kd_rate has skew 13.3 (a classic rare-event long tail;
    plain SD is 0.0363 vs. the robust estimate's 0.0104, more than 3x
    larger and pulled by the tail), and several usage columns skew 3-6.
    Using ONE method uniformly -- rather than z-score for the clean
    columns and robust for the skewed ones -- avoids reintroducing a
    mixed-footing average across columns (the exact problem the per-call
    min-max scaling this replaces was already causing). Verified this
    costs nothing on the clean columns: age's plain SD (4.14) and its
    robust estimate (4.21) are functionally identical.

    weight_class: if given, each column's median/scale is computed from
    fighter-fight observations in THAT division only, falling back to the
    promotion-wide value when the division has fewer than
    min_division_observations non-null values for that column, or when
    the division's scale is degenerate (found for real: dynamic_kd_rate in
    three lighter/lower-power divisions, dynamic_sub_att_rate in HW, where
    most fighters share the same near-zero rate for that stat). None
    (default) -> promotion-wide for every column.

    Checked per-column SD by division vs. promotion-wide across all 28
    columns before deciding division-scoping was worth doing at all:
    physical measures barely differ by division (1.25-1.53x spread across
    divisions) -- the "flyweight vs. heavyweight" intuition doesn't show up
    in within-division SPREAD, only in the mean -- but dynamic_kd_rate
    differs 7.35x (heavyweight power variance dwarfs bantamweight's) and
    several grappling-usage columns differ ~2x. Scoping uniformly costs
    nothing where it doesn't matter and fixes real distortion where it
    does, rather than special-casing which columns get it.

    Computed fresh from `df` as passed in, every call -- if the caller has
    already filtered to as_of, this reference reflects the population as
    of that date too, with no separate temporal-scoping logic needed here
    (mirrors generate_fighter_profile's own as_of handling). Never cache
    or precompute this globally: doing so would leak future population
    data into a retrospective/backtest call exactly the way S3 (see
    data_dictionary.md) leaked future opponent stats before as_of existed.
    """
    long = _build_population_long_table(df, columns)

    promo_scale = {}
    for c in columns:
        _, scale, _ = _median_mad_scale(long[c])
        promo_scale[c] = scale

    if weight_class is None or pd.isna(weight_class):
        return promo_scale

    div_long = long[long['weight_class_cleaned'] == weight_class]
    scale_ref = {}
    for c in columns:
        _, div_scale, n = _median_mad_scale(div_long[c])
        if n >= min_division_observations and pd.notna(div_scale):
            scale_ref[c] = div_scale
        else:
            # Too few division observations for a stable estimate, or a
            # degenerate (zero-spread) division -- promotion-wide instead
            # of trusting an unstable small sample or dividing by zero.
            scale_ref[c] = promo_scale[c]
    return scale_ref


def _compute_robust_center_scale_reference(df, columns, weight_class=None,
                                            min_division_observations=MIN_DIVISION_OBSERVATIONS_FOR_SCALING):
    """
    {column: (median, scale)} -- same division-scoped-with-promotion-wide-
    fallback logic as _compute_robust_scale_reference (division median/MAD
    when the division has >= min_division_observations non-null values and
    a non-degenerate scale, promotion-wide otherwise), but also returns the
    median. _compute_robust_scale_reference only returns scale because its
    one caller (calculate_similarity_differences) scales a DIFFERENCE
    between two fighters' raw values -- it never needs a center. Classifying
    one fighter's raw value as high/low/typical needs both, hence this
    sibling rather than changing that function's return shape and risking
    its existing caller.
    """
    long = _build_population_long_table(df, columns)

    promo_ref = {}
    for c in columns:
        promo_ref[c] = _median_mad_scale(long[c])[:2]

    if weight_class is None or pd.isna(weight_class):
        return promo_ref

    div_long = long[long['weight_class_cleaned'] == weight_class]
    ref = {}
    for c in columns:
        med, scale, n = _median_mad_scale(div_long[c])
        if n >= min_division_observations and pd.notna(scale):
            ref[c] = (med, scale)
        else:
            ref[c] = promo_ref[c]
    return ref


ARCHETYPE_Z_COLUMNS = [
    'dynamic_ground_strikes_share', 'dynamic_ctrl_time_share',
    'dynamic_td_accuracy', 'dynamic_td_attempt_rate',
    'dynamic_ground_strikes_per_control_minute', 'dynamic_sub_attempts_per_control_minute',
    'dynamic_kd_rate', 'dynamic_sig_strikes_attempt_rate',
]


def classify_fighter_archetype(df, fighter_name, as_of=None):
    """
    Two continuous, division-scoped robust-z composite scores describing a
    fighter's grappling style -- built from generate_fighter_profile's
    dynamic_* snapshot, reusing the exact same S4 scaling machinery
    (_build_population_long_table / _median_mad_scale, division-scoped with
    the MIN_DIVISION_OBSERVATIONS_FOR_SCALING promotion-wide fallback) that
    calculate_similarity_differences already uses, not a new statistic.

    grappling_orientation: how much of this fighter's game is spent
    imposing grappling at all (share of strikes on the ground, share of
    the fight spent in control, takedown accuracy and attempt rate) vs.
    staying largely on the feet. Built hierarchically, not as a flat
    5-column average: dynamic_ground_strikes_share and dynamic_ctrl_time_share
    are correlated (r=0.69 in this dataset, both just describe "how much
    ground time"), so they're first averaged into one grappling_dominance
    sub-score, THEN averaged with td_accuracy and td_attempt_rate (each
    only r=0.28-0.30 with grappling_dominance, r=-0.07 to each other) --
    a flat average would silently double-count the ground/control-time
    pair against the other two.

    ground_game_style: once grappling is happening, whether that time is
    spent hunting a finish (positive dynamic_sub_attempts_per_control_minute
    contribution) or piling up volume strikes (positive
    dynamic_ground_strikes_per_control_minute contribution) --
    z(ground_strikes_per_control_minute) - z(sub_attempts_per_control_minute).
    Near zero means genuinely balanced between the two, not "no data" (see
    ground_strikes_per_control_minute_max_fight_share /
    sub_attempts_per_control_minute_max_fight_share on the returned profile
    for whether either input rate itself rests on a thin or single-fight-
    concentrated evidence base before trusting this score).

    striking_style: independent of orientation -- describes HOW a fighter
    strikes, not how much of their game is standing vs. grappling.
    z(kd_rate) - z(sig_strikes_attempt_rate): positive means power-leaning
    (knockdowns relative to head strikes landed, already pace-normalized by
    its own definition -- see calculate_striking_power), negative means
    volume-leaning (high output, few knockdowns). The two inputs are
    genuinely uncorrelated in this dataset (r=-0.04 across 14,519
    fighter-fight observations), so this isn't double-counting one signal
    -- pace and power are separate questions. Checked against real
    reputations before shipping: Alex Pereira and Israel Adesanya (known
    power strikers) both read kd_rate~0.021, sig_strikes_attempt_rate~8;
    Max Holloway and Merab Dvalishvili (known volume strikers) read
    kd_rate 0.001-0.005, attempt_rate 10-14 -- a clean, sizeable
    separation on both inputs in the expected direction.

    Verified against the pre-registered roster (orientation / style, on
    the current dataset): Khabib Nurmagomedov (fighter_url=032cc3922d871c7f,
    LW) 1.93 / 4.75 -- high orientation, strongly positive style,
    ground-and-pound. Islam Makhachev (fighter_url=275aca31f61ba28c, WW)
    1.23 / -1.87 -- grappler, strongly negative style, control-sub. Jailton
    Almeida (fighter_url=41e83a89929d1327, HW) 2.87 / 0.00 -- highest
    orientation of the seven, but style dead-center: balanced on the
    ground, not an unresolved case. Israel Adesanya
    (fighter_url=1338e2c7480bdf9e, MW) -1.18 / -0.13 and Michael Page
    (fighter_url=a67d071163962af8, MW) -1.06 / -0.97 -- strongly negative
    orientation, pure strikers. Jon Jones (fighter_url=07f72a2a7591b409, HW)
    0.71 / 2.14 and Petr Yan (fighter_url=d661ce4da776fc20, BW) 0.60 / 4.45
    -- moderate orientation, ground-and-pound when it hits the mat. Read
    Yan's style score alongside his
    ground_strikes_per_control_minute_max_fight_share=0.409: 41% of his
    career ground-strike volume came from one fight (his 2020-07-11 TKO of
    Jose Aldo, fight_url=0f9be7ac405772f8), so it reflects one dominant
    performance more than a sustained pattern.

    archetype_label buckets the two scores using terciles (30th/70th
    percentile) of this SAME function's output, run once across every
    fighter with >=8 career fights (800 fighters, data through 2026-10-03)
    -- restricted to that
    subpopulation because ground_game_style's spread grows sharply with
    career length (share with |ground_game_style|>3 goes from 2.5% at 3-4
    fights to 24.3% at 13+), which is shrinkage correctly letting fighters
    with real evidence diverge from the prior, not noise -- but it means
    cut-points from the WHOLE population would be dominated by
    inexperienced fighters clustered near the shrinkage prior rather than
    by fighters whose ground game has actually shown itself. Both
    distributions are unimodal with no natural gap between clusters (MMA
    styles form a spectrum here, not discrete groups) -- these percentile
    cut-points are a disclosed convention, not a discovered boundary:
    ARCHETYPE_ORIENTATION_STRIKER_PCT30=-0.335, _GRAPPLER_PCT70=0.361,
    ARCHETYPE_STYLE_CONTROL_SUB_PCT30=-0.917, _GROUND_AND_POUND_PCT70=1.233.
    A fighter just past a cut-point gets the label on a hair: Robbie Lawler
    (fighter_url=f2925e6db404bf1d) reads orientation 0.363, so he's a
    "mostly a grappler, ground-and-pound-leaning" by 0.002 -- read the scores, not
    only the label, near an edge.

    Labels, applied hierarchically (style only distinguishes fighters who
    are grappling in the first place): orientation<=-0.335 -> "mostly a
    striker" (style not considered); orientation>=0.361 -> grappler, then
    by style: <=-0.917 "mostly a grappler, submission-leaning", >=1.233
    "mostly a grappler, ground-and-pound-leaning", between "mostly a
    grappler, mixes submissions and ground strikes"; otherwise "mixes
    striking and grappling". None when grappling_orientation is NaN (no
    scoreable style data at all).

    The labels describe STYLE (how a fighter spends their time), not
    skill: "mixes striking and grappling" says nothing about being good at
    either. For strengths/weaknesses see assess_defensive_vulnerability.
    """
    # Resolve the name on the FULL df: before as_of the fighter may have
    # fought under a different name (see resolve_fighter_url).
    fighter = resolve_fighter_url(df, fighter_name) or fighter_name
    df_scoped = df
    if as_of is not None:
        df_scoped = df[pd.to_datetime(df['event_date']) < pd.to_datetime(as_of)]

    profile = generate_fighter_profile(df_scoped, fighter)
    weight_class = profile['weight_class_cleaned'].values[0]
    ref = _compute_robust_center_scale_reference(df_scoped, ARCHETYPE_Z_COLUMNS, weight_class)

    def z(col):
        val = profile[col].values[0]
        med, scale = ref[col]
        if pd.isna(val) or pd.isna(scale):
            return np.nan
        return (val - med) / scale

    grappling_dominance = np.nanmean([z('dynamic_ground_strikes_share'), z('dynamic_ctrl_time_share')])
    orientation = round(np.nanmean(
        [grappling_dominance, z('dynamic_td_accuracy'), z('dynamic_td_attempt_rate')]), 3)
    style = round(
        z('dynamic_ground_strikes_per_control_minute') - z('dynamic_sub_attempts_per_control_minute'), 3)
    striking_style = round(z('dynamic_kd_rate') - z('dynamic_sig_strikes_attempt_rate'), 3)
    profile['grappling_orientation'] = orientation
    profile['ground_game_style'] = style
    profile['striking_style'] = striking_style
    profile['archetype_label'] = _archetype_label(orientation, style)

    return profile[['fighter', 'fighter_url', 'weight_class_cleaned',
                     'grappling_orientation', 'ground_game_style', 'striking_style', 'archetype_label',
                     'ground_strikes_per_control_minute_max_fight_share',
                     'sub_attempts_per_control_minute_max_fight_share']]


ARCHETYPE_ORIENTATION_STRIKER_PCT30 = -0.335
ARCHETYPE_ORIENTATION_GRAPPLER_PCT70 = 0.361
ARCHETYPE_STYLE_CONTROL_SUB_PCT30 = -0.917
ARCHETYPE_STYLE_GROUND_AND_POUND_PCT70 = 1.233


def _archetype_label(orientation, style):
    """See classify_fighter_archetype's docstring for how these cut-points
    were derived and why hierarchically (style only means something once a
    fighter is grappling at all)."""
    if pd.isna(orientation):
        return None
    if orientation <= ARCHETYPE_ORIENTATION_STRIKER_PCT30:
        return 'mostly a striker'
    if orientation >= ARCHETYPE_ORIENTATION_GRAPPLER_PCT70:
        if pd.isna(style):
            return 'mostly a grappler, ground style unknown'
        if style <= ARCHETYPE_STYLE_CONTROL_SUB_PCT30:
            return 'mostly a grappler, submission-leaning'
        if style >= ARCHETYPE_STYLE_GROUND_AND_POUND_PCT70:
            return 'mostly a grappler, ground-and-pound-leaning'
        return 'mostly a grappler, mixes submissions and ground strikes'
    return 'mixes striking and grappling'


# {column: (raw_attempted_column_stem, 'own'|'opp', prior_strength_k, divisor)}
# -- the 14 STYLE_SIMILARITY_COLUMNS whose reliability depends on how much
# real exposure (attempts, attempts faced, or control-minutes) backs the
# cumulative value entering a given fight. 'own' reads the stem off THIS
# fighter's side (accuracy, and the two _per_control_minute columns, whose
# exposure is cumulative control-minutes); 'opp' reads it off the
# OPPONENT's side (defence -- exposure is attempts FACED, not thrown). k is
# the beta-binomial-MLE-fit prior strength for the 12 accuracy/defence
# columns and 30.0 (the control-minute shrinkage constant) for the two
# _per_control_minute columns, whose exposure isn't binomial. It is used as a
# WEIGHTING constant, not a reliability: strikes cluster within fights, so a
# rate's real reliability at a given exposure is lower than n/(n+k)
# implies, even though k calibrates predictions well. The 10 body/leg/
# clinch/distance/ground accuracy+defence columns stay unshrunk at the
# source and are evidence-weighted here instead (see
# canonical_project_state.md, opponent-similarity section, for why
# shrinking them directly biases the ranking). dynamic_td_accuracy/
# _defence and the two _per_control_minute columns are already shrunk at
# the source and their k matches that shrinkage's prior_strength, so
# evidence_weighting and the stored value agree on how much an attempt
# count is worth trusting. dynamic_sig_strikes_accuracy/_defence have no
# entry: they aren't in STYLE_SIMILARITY_COLUMNS (computed by the pipeline,
# never consumed by opponent-similarity), so there is nothing to weight.
SIMILARITY_EXPOSURE_SPEC = {
    'dynamic_body_strikes_accuracy': ('body_strikes_attempted', 'own', 30.49, 1.0),
    'dynamic_body_strikes_defence': ('body_strikes_attempted', 'opp', 30.18, 1.0),
    'dynamic_leg_strikes_accuracy': ('leg_strikes_attempted', 'own', 28.19, 1.0),
    'dynamic_leg_strikes_defence': ('leg_strikes_attempted', 'opp', 23.87, 1.0),
    'dynamic_clinch_strikes_accuracy': ('clinch_strikes_attempted', 'own', 30.25, 1.0),
    'dynamic_clinch_strikes_defence': ('clinch_strikes_attempted', 'opp', 36.13, 1.0),
    'dynamic_distance_strikes_accuracy': ('distance_strikes_attempted', 'own', 36.09, 1.0),
    'dynamic_distance_strikes_defence': ('distance_strikes_attempted', 'opp', 44.45, 1.0),
    'dynamic_ground_strikes_accuracy': ('ground_strikes_attempted', 'own', 27.34, 1.0),
    'dynamic_ground_strikes_defence': ('ground_strikes_attempted', 'opp', 25.85, 1.0),
    'dynamic_td_accuracy': ('td_attempted', 'own', 21.74, 1.0),
    'dynamic_td_defence': ('td_attempted', 'opp', 11.50, 1.0),
    'dynamic_ground_strikes_per_control_minute': ('ctrl_in_secs', 'own', 30.0, 60.0),
    'dynamic_sub_attempts_per_control_minute': ('ctrl_in_secs', 'own', 30.0, 60.0),
}


def _compute_exposure_table(df, columns):
    """
    {column: DataFrame(fighter_url, event_date, exposure, exposure_through)}
    -- `exposure` is cumulative exposure ENTERING each fight (the state a
    past opponent's stored dynamic_* value reflects); `exposure_through`
    adds that fight itself (the state generate_fighter_profile reflects).
    Exposure means own attempts for accuracy, attempts FACED
    for defence, cumulative control-minutes for the two
    _per_control_minute columns) for every column in `columns` that has a
    SIMILARITY_EXPOSURE_SPEC entry. This is the same quantity
    _shrink_rate's own "total" argument holds for that column at that
    exact point in a fighter's career -- reused here to evidence-weight
    calculate_similarity_differences, not to change any stored dynamic_*
    column. Computed fresh from df every call, never cached -- same
    as_of-leakage rule as _compute_robust_scale_reference (its docstring).

    One row per (fighter_url, event_date); a fighter who fought twice on
    the same date (a same-night doubleheader -- see
    data_integrity_and_invariants.md, 2 fighter-nights across 761 events)
    collapses to one row via keep='last', since a lookup needs a single
    deterministic answer and the underlying dynamic_* state machine has
    the identical order-dependent ambiguity for those exact rows already.
    """
    relevant = [c for c in columns if c in SIMILARITY_EXPOSURE_SPEC]
    tables = {}
    if not relevant:
        return tables
    # ['event_date', 'fight_url'], not event_date alone -- every chronological
    # state machine in this project sorts this way (see
    # data_integrity_and_invariants.md) so a same-day doubleheader resolves
    # deterministically rather than by incidental input row order.
    df_sorted = df.sort_values(['event_date', 'fight_url'], kind='stable')
    for col in relevant:
        raw_stem, source, k, divisor = SIMILARITY_EXPOSURE_SPEC[col]
        frames = []
        for side, opp in [('fighter_1', 'fighter_2'), ('fighter_2', 'fighter_1')]:
            src_side = side if source == 'own' else opp
            raw_col = f'{raw_stem}_{src_side}'
            frames.append(pd.DataFrame({
                'fighter_url': df_sorted[f'fighter_url_{side}'].values,
                'event_date': df_sorted['event_date'].values,
                'fight_url': df_sorted['fight_url'].values,
                'raw': (df_sorted[raw_col].fillna(0) / divisor).values,
            }))
        long = pd.concat(frames, ignore_index=True).sort_values(['fighter_url', 'event_date', 'fight_url'], kind='stable')
        # cumsum includes the current row; subtracting it back out gives
        # the cumulative total ENTERING this fight, not including it.
        long['exposure_through'] = long.groupby('fighter_url')['raw'].cumsum()
        long['exposure'] = long['exposure_through'] - long['raw']
        tables[col] = long[['fighter_url', 'event_date', 'exposure', 'exposure_through']].drop_duplicates(
            subset=['fighter_url', 'event_date'], keep='last').reset_index(drop=True)
    return tables


def _gini_mean_difference(x):
    """
    Mean absolute difference between every pair of values in a population
    -- a scale-consistent "how far apart are two random draws from this
    population" measure, used as calculate_similarity_differences'
    evidence_weighting imputation target for a column too thin on
    evidence to trust its own observed value. O(n log n) via the sorted-
    values identity (sum_i (2i-n-1)*x_i for 1-indexed sorted x), not the
    naive O(n^2) all-pairs sum.
    """
    x = np.sort(np.asarray(x, dtype=float))
    n = len(x)
    if n < 2:
        return np.nan
    idx = np.arange(1, n + 1)
    return 2 * np.sum((2 * idx - n - 1) * x) / (n * (n - 1))


def _compute_expected_difference_reference(df, columns, weight_class=None,
                                            min_division_observations=MIN_DIVISION_OBSERVATIONS_FOR_SCALING):
    """
    {column: expected scaled |difference| between two random fighters} --
    what calculate_similarity_differences' evidence_weighting imputes for
    a column too thin on evidence to trust: gini_mean_difference(population
    raw values) / scale, on the same division-scoped-with-promotion-wide-
    fallback population _compute_robust_scale_reference itself uses for
    that column, so a fully-unknown column contributes neither "similar"
    nor "different" -- just the population's own typical spread. NOT a
    constant across columns (promotion-wide range 1.09-1.53 across the 14
    SIMILARITY_EXPOSURE_SPEC columns) -- must be computed per column.
    """
    long = _build_population_long_table(df, columns)
    scale_reference = _compute_robust_scale_reference(df, columns, weight_class, min_division_observations)

    def _gmd_over_scale(values, scale):
        if scale is None or pd.isna(scale) or scale == 0:
            return np.nan
        vals = pd.Series(values).dropna().values
        if len(vals) < 2:
            return np.nan
        return _gini_mean_difference(vals) / scale

    promo_ref = {c: _gmd_over_scale(long[c], scale_reference.get(c)) for c in columns}

    if weight_class is None or pd.isna(weight_class):
        return promo_ref

    div_long = long[long['weight_class_cleaned'] == weight_class]
    ref = {}
    for c in columns:
        div_vals = div_long[c].dropna()
        if len(div_vals) >= min_division_observations:
            div_val = _gmd_over_scale(div_vals, scale_reference.get(c))
            ref[c] = div_val if pd.notna(div_val) else promo_ref[c]
        else:
            ref[c] = promo_ref[c]
    return ref


def calculate_similarity_differences(df, future_profile, career_dataset, columns_to_compare, min_columns=None,
                                      axis_map=None, weight_class=None,
                                      min_division_observations=MIN_DIVISION_OBSERVATIONS_FOR_SCALING,
                                      evidence_weighting=True):
    """
    Signed, SCALED differences between a future opponent's profile and
    each of a fighter's past opponents (from create_fighter_career_dataset's
    opponent_* columns), summed into one total_difference per past
    opponent and sorted smallest-first (most similar first).

    df: the source dataset -- used ONLY to compute the population scaling
    reference (see _compute_robust_scale_reference), not re-filtered or
    re-joined here. Pass the same (as_of-filtered, if applicable) df the
    caller built future_profile/career_dataset from.

    weight_class: if given, comparisons are scaled against THAT division's
    own population (falling back to promotion-wide below
    min_division_observations non-null values, or on a degenerate
    division) instead of promotion-wide for everything. find_most_similar_past_opponents
    passes the future opponent's own division here, since that's the
    relevant context: "how similar is this, by the standards of the fight
    actually being prepped for."

    axis_map: optional {axis_name: [columns]} (e.g. STYLE_SIMILARITY_AXES)
    to additionally report a per-axis mean |diff| (axis_<name>_difference)
    and coverage count (axis_<name>_n_compared), alongside the existing
    flat total_difference/n_columns_compared computed over ALL of
    columns_to_compare. Added once STYLE_SIMILARITY_COLUMNS grew past 6
    columns (power/output-pace/striking-placement/phase-preference/
    grappling axes): a single flat mean over 20+ columns implicitly
    overweights whichever theme happens to own the most columns (grappling
    columns alone would otherwise outnumber pure-striking ones and quietly
    dominate the average) and collapses "similar in power, different in
    grappling" into one number that can't say which. total_difference is
    kept as-is for ranking/sorting -- it is NOT replaced by an average of
    the axes -- so existing callers (and the sort itself) are unaffected;
    axis_map only adds columns. Columns not covered by any axis in
    axis_map still count toward total_difference as before; a column in
    axis_map not present in columns_to_compare is silently skipped rather
    than erroring, so a caller can pass a shared axis_map even when calling
    with a column subset. No min_columns-style floor is applied per axis in
    this pass -- an axis's own size varies a lot (power is 1 column,
    grappling is several), so a single coverage rule wouldn't fit both;
    axis_<name>_n_compared is exposed so a caller can apply their own
    judgment per axis instead.

    min_columns: minimum number of compared columns that must have real
    (non-NaN) data before a past opponent gets a ranked total_difference.
    None (default) -> require ALL columns when comparing 3 or fewer are
    actually AVAILABLE for this call, allow one missing when 4+ are
    available. "Available" means non-NaN on the FUTURE OPPONENT specifically
    -- a column the future opponent is themselves NaN on (e.g. the
    _per_control_minute columns for anyone with literally zero career
    control-minutes on record)
    can never be compared for ANY candidate in this call, since a NaN
    future_value drops that column for every row (see the S1 fix below).
    The default is computed from that achievable ceiling, not from
    len(columns_to_compare), for exactly this reason: computing it from the
    nominal column count instead is a real bug that shipped and was only
    caught by accident -- Jack Della Maddalena's own career control-time
    never clears the 5-minute floor, so his profile is NaN on both
    _per_control_minute columns, capping every candidate's achievable
    n_columns_compared at 23 of 25; with min_columns fixed at "25 - 1 = 24"
    regardless, no candidate could ever clear it, and
    find_most_similar_past_opponents(df, 'Islam Makhachev', 'Jack Della
    Maddalena') -- the flagship example used throughout this project's own
    docs -- silently returned NaN for all 18 candidates. Checked how common
    this is before fixing it, not just patched the one case: 40.3% of a
    600-fighter sample are missing 2+ style columns on their own profile,
    meaning 40.3% of real future-opponent calls were structurally incapable
    of ever producing a ranked result under the old fixed-at-26 default.
    A row below the (now call-specific) floor keeps its per-column diffs
    and its n_columns_compared count in the output, but its total_difference
    is NaN so it sorts to the bottom rather than winning the ranking on a
    thin subset -- averaging |diff| over only the present columns grades a
    data-poor candidate on an easier, smaller test, so incompleteness
    would otherwise read as similarity. Callers wanting a usable list
    should take rows where total_difference.notna(), or filter on
    n_columns_compared directly. An explicitly-passed min_columns is
    honored as given, not adjusted -- only the auto-computed default
    accounts for the future opponent's own gaps.

    Fixes a real bug in the notebook this was adapted from: it summed raw,
    unscaled absolute differences across columns living on wildly
    different scales (0-1 accuracy rates alongside tens-of-strikes raw
    counts and 60-90 inches of reach), so whichever column happened to
    have the largest raw numeric range dominated total_difference
    regardless of how meaningful the gap actually was. Each compared
    column is scaled by a robust population-referenced spread (see
    _compute_robust_scale_reference) before differencing, so every column
    contributes comparably.

    This scaling was originally a per-call min-max over just
    {this fighter's own past opponents} U {the future opponent} -- a set
    of maybe 5-20 values. Replaced (2026-09) because that made scores
    incomparable across different find_most_similar_past_opponents calls,
    let one outlier candidate shift every other score by double-digit
    percent (removing one candidate from a real call moved every other
    score up to 30% and reordered 8 of 19 ranks), and produced degenerate
    0/1 scores for a fighter with only 2-3 past opponents. Scaling against
    a stable, population-sized reference instead (division-scoped where
    there's enough data, promotion-wide otherwise) fixes all three: scores
    from different calls are on the same footing, one candidate can't move
    another's score, and even a 1-past-opponent career gets a well-defined
    scale to compare against.

    Separately, the notebook's default column selector used lowercase
    keyword substrings ('height', 'reach') against columns actually named
    'Height (m)'/'Reach (in)' (capitalized) -- a case-sensitive `in` check
    that silently matched neither, so despite the stated intent, physical
    measurables never actually made it into either comparison the
    notebook ran. This function takes columns_to_compare explicitly
    instead of an auto-detected default, so that mismatch can't recur.

    If both future_profile and career_dataset carry stance data (Stance /
    opponent_Stance), a stance_match column ('same'/'different'/'unknown')
    is attached too -- informational only, not part of total_difference or
    the sort. Stance is categorical, not a subtractable numeric quantity,
    so it's surfaced as a flag next to the score rather than blended into
    it (see generate_fighter_profile). Missing on a df built before the
    Stance pipeline addition (e.g. plain v2_6.csv) -- the column is simply
    omitted in that case, not an error.

    evidence_weighting: True (default) down-weights a column's contribution
    to total_difference toward a population-typical "expected difference"
    (see _compute_expected_difference_reference) in proportion to how much
    real exposure backs BOTH the candidate's and the future opponent's
    value on that column, for the 14 columns in SIMILARITY_EXPOSURE_SPEC.
    Per column, per candidate: w = (e_candidate / (e_candidate + k)) *
    (e_future / (e_future + k)) -- algebraically the same weight
    _shrink_rate itself places on observed vs. prior data, since
    (count + k*p)/(total + k) = w*(count/total) + (1-w)*p with
    w = total/(total+k). adjusted_|diff| = w*|diff| + (1-w)*expected_diff.
    Exists because the 10 body/leg/clinch/distance/ground accuracy and
    defence columns (plus the already-shrunk dynamic_td_accuracy/_defence
    and _per_control_minute columns, weighted the same way for consistency)
    stay UNSHRUNK at the source -- shrinking them directly biases the ranking
    (see canonical_project_state.md): shrinkage pulls a thin-evidence
    candidate's raw value toward the population prior, which then LOOKS like
    real, present evidence to total_difference's plain mean-of-available
    (it still counts toward n_columns_compared) even though it carries
    almost none -- systematically promoting thin-record opponents up the
    ranking. Measured across 1,388 real matchup calls: shrinking the td
    pair moved mean per-call Spearman(exposure, rank change) by -0.27 (raw
    -> td shrunk), and additionally shrinking the other 14 strike columns
    moved it a further -0.44. With evidence weighting on the unshrunk
    columns the production bias (-0.233, 95% CI [-0.260, -0.207], 600 calls,
    vs. the pre-phase-1 raw ranking) becomes +0.009 (CI [-0.020, +0.038]).
    These figures were measured on the 27-column set that still included
    head accuracy/defence; they have not been re-measured on the current 25.
    Dropping a thin column outright would grade that candidate on an easier,
    smaller test, the failure min_columns already exists to prevent (see
    above) -- reasoned, not measured; a weighted mean (sum of w*|diff| over
    sum of w) is scale-invariant in the weights, so a uniformly thin
    candidate cancels its own down-weighting, and removed only about 28% of
    the bias when tested. Imputing a population-typical difference instead
    means an unknown column reads as neither similar nor different, and
    n_columns_compared/min_columns are untouched --
    effective_columns_compared (new output column, sum of w over non-NaN
    columns, column-equivalents) exposes the weighted coverage instead of
    gating on it. False reproduces the pre-evidence-weighting behavior
    exactly (bit-identical total_difference) -- calculate_physical_similarity
    passes this, since physical columns have no exposure model.
    """
    if future_profile.shape[0] != 1:
        raise ValueError("Future opponent profile must contain exactly one row.")

    if min_columns is None:
        future_available = int(future_profile[columns_to_compare].notna().sum(axis=1).values[0])
        min_columns = future_available if future_available <= 3 else future_available - 1

    scale_reference = _compute_robust_scale_reference(df, columns_to_compare, weight_class,
                                                        min_division_observations)

    exposure_tables, expected_diff_reference, future_exposure, future_event_date = {}, {}, {}, None
    if evidence_weighting:
        exposure_tables = _compute_exposure_table(df, columns_to_compare)
        if exposure_tables:
            expected_diff_reference = _compute_expected_difference_reference(
                df, list(exposure_tables.keys()), weight_class, min_division_observations)
            future_url = future_profile['fighter_url'].values[0]
            future_event_date = future_profile.get('profile_event_date')
            future_event_date = future_event_date.values[0] if future_event_date is not None else None
            for column, exp_table in exposure_tables.items():
                match = exp_table[(exp_table['fighter_url'] == future_url) &
                                   (exp_table['event_date'] == future_event_date)]
                # 'exposure_through': the profile includes its last fight.
                future_exposure[column] = match['exposure_through'].values[0] if len(match) else 0.0

    result = career_dataset[['opponent', 'opponent_fighter_url']].copy()
    if 'event_date' in career_dataset.columns:
        # The date fighter actually met this past opponent -- makes a
        # rematch's duplicate rows self-explaining, and lets a caller see
        # which meeting's as-of stats a style comparison rests on.
        result['fight_date'] = career_dataset['event_date'].values

    if 'Stance' in future_profile.columns and 'opponent_Stance' in career_dataset.columns:
        future_stance = future_profile['Stance'].values[0]
        result['stance_match'] = career_dataset['opponent_Stance'].apply(
            lambda past_stance: _stance_match_label(future_stance, past_stance)
        )

    abs_diffs = {}
    weights = {}

    for column in columns_to_compare:
        career_column = f'opponent_{column}'
        if career_column not in career_dataset.columns:
            raise ValueError(f"Column '{career_column}' not found in fighter career dataset.")

        future_value = future_profile[column].values[0]
        past_values = career_dataset[career_column]

        scale = scale_reference.get(column)

        if scale is None or pd.isna(scale) or scale == 0 or pd.isna(future_value):
            # No usable population-wide spread estimate for this column
            # (shouldn't happen with real data -- promotion-wide has
            # thousands of observations for every column -- but guarded
            # the same way a zero-range column used to be: NaN, not 0.0,
            # so it drops out of the mean below instead of reading as a
            # perfect match), OR the future opponent's own value is
            # missing, in which case there's nothing to difference
            # against regardless of how well-estimated the scale is.
            scaled_diff = pd.Series(np.nan, index=career_dataset.index)
        else:
            # The scale's center (median) cancels out of a plain
            # difference between two values -- only the SPREAD matters
            # for how far apart they are relative to what's typical, so
            # there's no need to track or subtract the median here.
            scaled_diff = (past_values - future_value) / scale

        result[f'diff_{column}'] = scaled_diff.values
        abs_diff = scaled_diff.abs()

        if evidence_weighting and column in exposure_tables:
            k = SIMILARITY_EXPOSURE_SPEC[column][2]
            exp_table = exposure_tables[column]
            cand_key = pd.DataFrame({
                'fighter_url': career_dataset['opponent_fighter_url'].values,
                'event_date': career_dataset['event_date'].values,
            })
            e_cand = cand_key.merge(exp_table, on=['fighter_url', 'event_date'], how='left')['exposure'].fillna(0).values
            w_cand = e_cand / (e_cand + k)
            e_future = future_exposure.get(column, 0.0)
            w_future = e_future / (e_future + k)
            w = w_cand * w_future
            expected_diff = expected_diff_reference.get(column, np.nan)
            present = abs_diff.notna().values
            adjusted = np.where(present, w * abs_diff.values + (1 - w) * expected_diff, np.nan)
            abs_diffs[column] = pd.Series(adjusted, index=career_dataset.index)
            weights[column] = pd.Series(np.where(present, w, np.nan), index=career_dataset.index)
        else:
            abs_diffs[column] = abs_diff
            weights[column] = pd.Series(np.where(abs_diff.notna().values, 1.0, np.nan), index=career_dataset.index)

    # total_difference is the MEAN of the available |diff| values per row,
    # not a sum with missing columns filled to 0. Filling-to-0 would make
    # a past opponent with NO data on any compared dimension score a
    # perfect 0.0 "total difference". But mean-of-available has its own
    # failure: a candidate scored on 1 of 3 columns is graded on an
    # easier, smaller test than one scored on all 3, so missing data
    # reads as similarity. n_columns_compared exposes how many columns a
    # score actually rests on, and any row below min_columns gets a NaN
    # total_difference so it sorts past the fully-compared candidates
    # instead of beating them on a thin subset. n_columns_compared and
    # min_columns are both unaffected by evidence_weighting -- they gate
    # on whether a column is PRESENT (non-NaN), not on how much it's
    # trusted; effective_columns_compared (below) reports the latter
    # separately rather than folding it into the same gate.
    stacked = pd.concat(list(abs_diffs.values()), axis=1)
    result['n_columns_compared'] = stacked.notna().sum(axis=1).values
    total = stacked.mean(axis=1, skipna=True)
    total[result['n_columns_compared'].values < min_columns] = np.nan
    result['total_difference'] = total.values

    if evidence_weighting:
        weights_stacked = pd.concat(list(weights.values()), axis=1)
        result['effective_columns_compared'] = weights_stacked.sum(axis=1, skipna=True).round(3).values

    if axis_map:
        for axis_name, axis_columns in axis_map.items():
            axis_cols_present = [c for c in axis_columns if c in abs_diffs]
            if not axis_cols_present:
                continue
            axis_stacked = pd.concat([abs_diffs[c] for c in axis_cols_present], axis=1)
            result[f'axis_{axis_name}_n_compared'] = axis_stacked.notna().sum(axis=1).values
            result[f'axis_{axis_name}_difference'] = axis_stacked.mean(axis=1, skipna=True).values

    return result.sort_values(by='total_difference').reset_index(drop=True)


def calculate_physical_similarity(df, future_profile, career_dataset, min_columns=None, weight_class=None):
    """Physical-similarity ranking (age, height, reach) of a fighter's past
    opponents against a future opponent. df, weight_class: see
    calculate_similarity_differences (population scaling reference).
    evidence_weighting=False: physical columns have no SIMILARITY_EXPOSURE_SPEC
    entry (no exposure model), so weighting would be a no-op -- skipped
    explicitly to avoid building the exposure/expected-difference references
    for nothing."""
    return calculate_similarity_differences(df, future_profile, career_dataset, PHYSICAL_SIMILARITY_COLUMNS,
                                             min_columns, weight_class=weight_class, evidence_weighting=False)


def calculate_style_similarity(df, future_profile, career_dataset, min_columns=None, weight_class=None,
                                evidence_weighting=True):
    """
    Fighting-style-similarity ranking of past opponents against a future
    opponent, across STYLE_SIMILARITY_COLUMNS. Also reports a per-axis
    breakdown (axis_<name>_difference / _n_compared) via STYLE_SIMILARITY_AXES
    -- see calculate_similarity_differences' axis_map docs -- so two
    fighters who land on a similar overall total_difference for different
    reasons (similar power, different grappling vs. similar grappling,
    different power) are distinguishable in the output, not collapsed into
    one number. df, weight_class, evidence_weighting: see
    calculate_similarity_differences (evidence_weighting on by default here,
    since 14 of these 25 columns have a SIMILARITY_EXPOSURE_SPEC entry).
    """
    return calculate_similarity_differences(df, future_profile, career_dataset, STYLE_SIMILARITY_COLUMNS,
                                             min_columns, axis_map=STYLE_SIMILARITY_AXES, weight_class=weight_class,
                                             evidence_weighting=evidence_weighting)


def find_most_similar_past_opponents(df, fighter_name, future_opponent_name, exclude_future_opponent=True,
                                     as_of=None, min_columns=None, evidence_weighting=True):
    """
    For fighter_name's upcoming fight against future_opponent_name, find
    which of fighter_name's PAST opponents most resemble future_opponent_name
    -- physically and stylistically, reported SEPARATELY (see module-level
    note on PHYSICAL_SIMILARITY_COLUMNS/STYLE_SIMILARITY_COLUMNS for why).
    Either fighter may be given as any name they have used, or a
    fighter_url / its id (see resolve_fighter_url).

    as_of: if set, only fights strictly before this date are used -- for
    both the future opponent's profile AND fighter_name's past-opponent
    set. Pass it for any retrospective or backtest call; without it a
    historical matchup silently uses the future opponent's stats as they
    stand today, after the fight in question and everything since. None
    (default) is correct only for a genuinely upcoming fight.

    min_columns: passed through to calculate_similarity_differences -- the
    minimum number of real (non-NaN) comparison columns a past opponent
    needs before it gets a ranked score rather than a NaN total_difference.
    None -> at most one missing column. Each returned frame also carries
    n_columns_compared so the caller can see what a score rests on.

    exclude_future_opponent: if True (default), drops future_opponent_name's
    own past meeting(s) with fighter_name from the comparison. Without
    this, a fighter who has already fought their upcoming opponent before
    will trivially rank their own past fight(s) against that person as
    the "most similar" match -- correct (it IS the same person) but not
    useful if the point is finding a genuinely DIFFERENT stand-in/analog
    fighter. Matched on fighter_url, not name, for the same
    identity-safety reason used throughout this project (two different
    fighters can share a name; URLs can't collide).

    evidence_weighting: passed through to the style call only (physical
    columns have no exposure model) -- see calculate_similarity_differences.

    Returns (physical_similarity_df, style_similarity_df), each sorted
    most-similar-first via total_difference (NaN, i.e. under-covered, rows
    last). Raises ValueError if either fighter has no fights in df (before
    as_of) -- e.g. a UFC debut, or a misspelled name.
    """
    # Resolve the name on the FULL df: before as_of the fighter may have
    # fought under a different name (see resolve_fighter_url).
    fighter = resolve_fighter_url(df, fighter_name) or fighter_name
    future_opponent = resolve_fighter_url(df, future_opponent_name) or future_opponent_name
    if as_of is not None:
        df = df[pd.to_datetime(df['event_date']) < pd.to_datetime(as_of)]

    future_profile = generate_fighter_profile(df, future_opponent)
    career_dataset = create_fighter_career_dataset(df, fighter)
    if career_dataset.empty:
        # create_fighter_career_dataset returns its unprocessed empty input
        # (see its own guard), which has no opponent_* columns -- without this
        # a debut fighter or a misspelled name surfaces as KeyError below.
        raise ValueError(f"No fights found for fighter '{fighter_name}'"
                         + (f" before {pd.to_datetime(as_of).date()}" if as_of is not None else ""))

    if exclude_future_opponent:
        future_opponent_url = future_profile['fighter_url'].values[0]
        career_dataset = career_dataset[career_dataset['opponent_fighter_url'] != future_opponent_url]

    # Scale comparisons against the future opponent's OWN division -- the
    # relevant context is "how similar is this by the standards of the
    # fight actually being prepped for," not the past opponent's division
    # or the promotion as a whole. See calculate_similarity_differences /
    # _compute_robust_scale_reference for why and the fallback if that
    # division doesn't have enough data.
    weight_class = future_profile['weight_class_cleaned'].values[0]
    physical = calculate_physical_similarity(df, future_profile, career_dataset, min_columns, weight_class)
    style = calculate_style_similarity(df, future_profile, career_dataset, min_columns, weight_class,
                                        evidence_weighting=evidence_weighting)
    return physical, style


'''14. Defensive vulnerability (where a fighter concedes, by area)'''

# area -> (landed_stem, attempted_stem, defence_key, accuracy_key). The two
# keys index SIMILARITY_EXPOSURE_SPEC: k_def (fighter side -- the ratio prior
# and evidence_weight, both measuring this fighter's DEFENCE exposure) and
# k_off (opponent side -- the opponent's prior OFFENSIVE accuracy, which is
# what the accuracy-column k was fit on). `head` is excluded (redundant with
# distance -- disattenuated correlation > 1, and head defence adds nothing to
# predicting distance outcomes out of sample) and so is `sig` (the union of
# everything). head+body+leg and distance+clinch+ground each partition sig
# strikes exactly, so areas must never be summed into one number: leg/body
# are subsets of distance/clinch/ground and any aggregate double-counts.
DEFENSIVE_VULNERABILITY_AREAS = {
    'td': ('td_landed', 'td_attempted', 'dynamic_td_defence', 'dynamic_td_accuracy'),
    'distance': ('distance_strikes_landed', 'distance_strikes_attempted',
                 'dynamic_distance_strikes_defence', 'dynamic_distance_strikes_accuracy'),
    'clinch': ('clinch_strikes_landed', 'clinch_strikes_attempted',
               'dynamic_clinch_strikes_defence', 'dynamic_clinch_strikes_accuracy'),
    'ground': ('ground_strikes_landed', 'ground_strikes_attempted',
               'dynamic_ground_strikes_defence', 'dynamic_ground_strikes_accuracy'),
    'leg': ('leg_strikes_landed', 'leg_strikes_attempted',
            'dynamic_leg_strikes_defence', 'dynamic_leg_strikes_accuracy'),
    'body': ('body_strikes_landed', 'body_strikes_attempted',
             'dynamic_body_strikes_defence', 'dynamic_body_strikes_accuracy'),
}
VULNERABILITY_ERA_WINDOW_YEARS = 3
VULNERABILITY_LABEL_MIN_EVIDENCE_WEIGHT = 0.5
VULNERABILITY_LABEL_MIN_FIGHTS = 3
VULNERABILITY_LABEL_Z = 1.0
VULNERABILITY_MAX_FIGHT_SHARE_MIN_ATTEMPTS = 5


def _compute_defensive_vulnerability_table(df):
    """
    One row per fighter-fight side (2 * len(df) rows, first half the
    fighter_1 sides, second half the fighter_2 sides, each in
    ['event_date', 'fight_url'] order), carrying for every area in
    DEFENSIVE_VULNERABILITY_AREAS:
      {a}_opp_attempts_now / {a}_opp_landed_now -- what this fighter's
        opponent threw / landed at them in THIS fight;
      {a}_expected_now -- opp_attempts_now x the opponent's prior offensive
        accuracy (their own career history entering the fight, against
        anyone, shrunk toward the era-local pooled rate with the accuracy
        column's k) -- what a typical result against this opponent would be;
      {a}_faced_before / {a}_landed_against_before / {a}_expected_before /
        {a}_fights_before -- the fighter's cumulative totals ENTERING this
        fight (fights = prior fights where the opponent threw >= 1 attempt).
    Rebuilt from the raw landed/attempted columns, never from the stored
    dynamic_*_defence columns: dynamic_td_defence is already shrunk, so
    reading it would shrink twice, and the raw strike-defence columns have no
    opponent- or era-adjustment.

    The era-local rate is the pooled success rate over every fighter-side in
    the ERA_WINDOW_YEARS strictly before the fight (falling back to all
    rows strictly before, then to the whole df, when a window is empty). It
    exists because raw success rates drift by era (opponent success at
    distance rose from 0.361 in 2011-15 to 0.438 in 2021-26): against an
    all-era population nearly every modern fighter would read "weak at
    distance". Same-day doubleheaders resolve through the fight_url
    tiebreak, as in every other state machine here.

    Computed fresh from `df` every call, never cached (same as-of leakage
    rule as _compute_robust_scale_reference).
    """
    d = df.copy()
    d['event_date'] = pd.to_datetime(d['event_date'])
    d = d.sort_values(['event_date', 'fight_url'], kind='stable').reset_index(drop=True)
    n = len(d)

    T = pd.DataFrame({
        'fighter_url': np.concatenate([d['fighter_url_fighter_1'].values, d['fighter_url_fighter_2'].values]),
        'event_date': np.concatenate([d['event_date'].values, d['event_date'].values]),
        'fight_url': np.concatenate([d['fight_url'].values, d['fight_url'].values]),
        'weight_class_cleaned': np.concatenate([d['weight_class_cleaned'].values, d['weight_class_cleaned'].values]),
    })
    T['pos'] = np.arange(2 * n)

    order = T.sort_values(['fighter_url', 'event_date', 'fight_url', 'pos'], kind='stable').index.values
    sorted_fighters = T['fighter_url'].values[order]

    def cum_before(values):
        s = pd.Series(np.asarray(values, dtype=float)[order])
        entering = s.groupby(sorted_fighters).cumsum().values - s.values
        out = np.empty(2 * n)
        out[order] = entering
        return out

    dates = d['event_date'].values
    unique_dates, inverse = np.unique(dates, return_inverse=True)
    window_start = (pd.DatetimeIndex(dates) - pd.DateOffset(years=VULNERABILITY_ERA_WINDOW_YEARS)).values
    hi = np.searchsorted(unique_dates, dates, side='left')
    lo = np.searchsorted(unique_dates, window_start, side='left')

    for area, (landed_stem, attempted_stem, defence_key, accuracy_key) in DEFENSIVE_VULNERABILITY_AREAS.items():
        landed_1 = d[f'{landed_stem}_fighter_1'].fillna(0).values.astype(float)
        landed_2 = d[f'{landed_stem}_fighter_2'].fillna(0).values.astype(float)
        att_1 = d[f'{attempted_stem}_fighter_1'].fillna(0).values.astype(float)
        att_2 = d[f'{attempted_stem}_fighter_2'].fillna(0).values.astype(float)

        own_landed = np.concatenate([landed_1, landed_2])
        own_att = np.concatenate([att_1, att_2])
        opp_landed = np.concatenate([landed_2, landed_1])
        opp_att = np.concatenate([att_2, att_1])

        prefix_landed = np.concatenate([[0.0], np.cumsum(np.bincount(inverse, weights=landed_1 + landed_2,
                                                                      minlength=len(unique_dates)))])
        prefix_att = np.concatenate([[0.0], np.cumsum(np.bincount(inverse, weights=att_1 + att_2,
                                                                   minlength=len(unique_dates)))])
        window_att = prefix_att[hi] - prefix_att[lo]
        before_att = prefix_att[hi]
        whole_rate = prefix_landed[-1] / prefix_att[-1] if prefix_att[-1] > 0 else np.nan
        with np.errstate(divide='ignore', invalid='ignore'):
            era_rate = np.where(window_att > 0, (prefix_landed[hi] - prefix_landed[lo]) / window_att,
                                np.where(before_att > 0, prefix_landed[hi] / before_att, whole_rate))
        era_rate = np.concatenate([era_rate, era_rate])

        own_landed_before = cum_before(own_landed)
        own_att_before = cum_before(own_att)
        opp_landed_before = np.concatenate([own_landed_before[n:], own_landed_before[:n]])
        opp_att_before = np.concatenate([own_att_before[n:], own_att_before[:n]])

        k_off = SIMILARITY_EXPOSURE_SPEC[accuracy_key][2]
        opponent_prior_accuracy = _shrink_rate(opp_landed_before, opp_att_before, k_off, era_rate)
        expected_now = opp_att * opponent_prior_accuracy

        T[f'{area}_opp_attempts_now'] = opp_att
        T[f'{area}_opp_landed_now'] = opp_landed
        T[f'{area}_expected_now'] = expected_now
        T[f'{area}_faced_before'] = cum_before(opp_att)
        T[f'{area}_landed_against_before'] = cum_before(opp_landed)
        T[f'{area}_expected_before'] = cum_before(expected_now)
        T[f'{area}_fights_before'] = cum_before((opp_att > 0).astype(float))
    return T


def _defensive_vulnerability_population(df_scoped):
    """The scoped table plus everything a per-fighter score needs from the
    population: pooled opponent success per area (p_bar) and the pre-fight
    log-ratio population the z-scores are referenced against (gated to
    labelable rows, division-scoped through
    _compute_robust_center_scale_reference)."""
    T = _compute_defensive_vulnerability_table(df_scoped)
    n = len(T) // 2
    p_bar, reference_columns = {}, {}
    temp = pd.DataFrame({'weight_class_cleaned': T['weight_class_cleaned'].values[:n]})
    for area, (_, _, defence_key, _) in DEFENSIVE_VULNERABILITY_AREAS.items():
        p_bar[area] = T[f'{area}_opp_landed_now'].sum() / T[f'{area}_opp_attempts_now'].sum()
        k_def = SIMILARITY_EXPOSURE_SPEC[defence_key][2]
        faced = T[f'{area}_faced_before'].values
        ratio = _shrink_rate(T[f'{area}_landed_against_before'].values, T[f'{area}_expected_before'].values,
                             k_def * p_bar[area], 1.0)
        weight = faced / (faced + k_def)
        labelable = ((faced > 0) & (weight >= VULNERABILITY_LABEL_MIN_EVIDENCE_WEIGHT)
                     & (T[f'{area}_fights_before'].values >= VULNERABILITY_LABEL_MIN_FIGHTS))
        log_ratio = np.where(labelable, np.log(ratio), np.nan)
        reference_columns[area] = f'{area}_log_vulnerability'
        temp[f'{area}_log_vulnerability_fighter_1'] = log_ratio[:n]
        temp[f'{area}_log_vulnerability_fighter_2'] = log_ratio[n:]
    return {'T': T, 'p_bar': p_bar, 'temp': temp, 'reference_columns': reference_columns, 'reference_cache': {}}


def _score_defensive_vulnerability(population, fighter_url, fighter_name):
    T = population['T']
    rows = T[T['fighter_url'] == fighter_url].sort_values(['event_date', 'fight_url'])
    latest = rows.iloc[-1]
    weight_class = latest['weight_class_cleaned']
    if weight_class not in population['reference_cache']:
        population['reference_cache'][weight_class] = _compute_robust_center_scale_reference(
            population['temp'], list(population['reference_columns'].values()), weight_class)
    reference = population['reference_cache'][weight_class]

    out = []
    for area, (_, _, defence_key, _) in DEFENSIVE_VULNERABILITY_AREAS.items():
        k_def = SIMILARITY_EXPOSURE_SPEC[defence_key][2]
        attempts_now = latest[f'{area}_opp_attempts_now']
        faced = latest[f'{area}_faced_before'] + attempts_now
        against = latest[f'{area}_landed_against_before'] + latest[f'{area}_opp_landed_now']
        expected = latest[f'{area}_expected_before'] + latest[f'{area}_expected_now']
        fights = latest[f'{area}_fights_before'] + (1.0 if attempts_now > 0 else 0.0)
        weight = faced / (faced + k_def) if faced > 0 else 0.0

        ratio = z = np.nan
        if faced > 0:
            ratio = _shrink_rate(against, expected, k_def * population['p_bar'][area], 1.0)
            median, scale = reference[population['reference_columns'][area]]
            z = (np.log(ratio) - median) / scale if pd.notna(scale) and scale != 0 else np.nan

        if faced == 0:
            label = None
        elif weight < VULNERABILITY_LABEL_MIN_EVIDENCE_WEIGHT or fights < VULNERABILITY_LABEL_MIN_FIGHTS or pd.isna(z):
            label = 'insufficient evidence'
        elif z >= VULNERABILITY_LABEL_Z:
            label = 'weak'
        elif z <= -VULNERABILITY_LABEL_Z:
            label = 'strong'
        else:
            label = 'typical'

        career_faced = rows[f'{area}_opp_attempts_now']
        max_fight_share = (career_faced.max() / career_faced.sum()
                           if career_faced.sum() >= VULNERABILITY_MAX_FIGHT_SHARE_MIN_ATTEMPTS else np.nan)

        out.append({
            'fighter': fighter_name, 'fighter_url': fighter_url, 'weight_class_cleaned': weight_class,
            'through_date': pd.Timestamp(latest['event_date']).strftime('%Y-%m-%d'), 'area': area,
            'attempts_faced': faced, 'landed_against': against, 'expected_landed_against': round(expected, 3),
            'vulnerability_ratio': round(ratio, 3) if pd.notna(ratio) else np.nan,
            'vulnerability_z': round(z, 3) if pd.notna(z) else np.nan,
            'evidence_weight': round(weight, 3), 'fights_with_exposure': int(fights),
            'max_fight_share': round(max_fight_share, 3) if pd.notna(max_fight_share) else np.nan,
            'vulnerability_label': label,
        })
    return pd.DataFrame(out)


def assess_defensive_vulnerability(df, fighter_name, as_of=None):
    """
    Where a fighter concedes, as a six-row vector (takedown, distance,
    clinch, ground, leg, body) -- not a scalar: these are near-unrelated
    skills (takedown defence correlates -0.04 to 0.25 with every other area,
    and no pair of areas exceeds 0.50)
    and the later "opponent strong where this fighter is weak" question
    needs the area, not an average. Complements classify_fighter_archetype,
    which describes style PREFERENCE: a low grappling_orientation says a
    fighter chooses not to grapple, not that they can't defend it.

    Per area, vulnerability_ratio is what the fighter has conceded divided by
    what those specific opponents would normally be expected to land in that
    era (observed / expected), shrunk toward 1.0 once with _shrink_rate and
    the existing SIMILARITY_EXPOSURE_SPEC k; vulnerability_z is its log
    z-scored against the division's own labelable population
    (_compute_robust_center_scale_reference). Higher = weaker; a ratio of
    1.20 means the fighter concedes 20% more than expected. attempts_faced
    is opponent attempts thrown at them; evidence_weight = faced / (faced + k)
    is a weighting constant, not a measured reliability (strikes cluster
    within fights, so real split-half reliability is well below what it
    implies -- which is why the label is also gated on fights).

    vulnerability_label is 'weak' (z >= 1), 'strong' (z <= -1) or 'typical'
    only when evidence_weight >= 0.5 AND the fighter has >= 3 fights with
    exposure in that area; otherwise 'insufficient evidence'; None when
    nothing has been faced (ratio and z are then NaN). max_fight_share is the
    largest single fight's share of attempts faced (NaN below 5 total) --
    flags a score resting on one fight.

    The state includes the fighter's LATEST fight (as generate_fighter_profile
    does). as_of scopes the dataset first, so the result equals a call on the
    pre-as_of df exactly and never sees later rows.

    Caveats that travel with the score: (a) it measures what a fighter
    concedes PER ATTEMPT -- not how often they're attacked or whether they
    win the exchange; (b) clinch and ground partly reflect choosing to trade
    in that position (Valentina Shevchenko, fighter_url=132deb59abae64b1,
    reads clinch-weak across many fights, largest single-fight share 0.19);
    (c) an opponent with little UFC history is represented only by the era
    rate, so a schedule of debutants gets era adjustment but little quality
    adjustment; (d) pre-2006 fights are thin; (e) takedown only: success per
    attempt falls as attempts within a fight rise (observed/expected 1.10
    at one attempt, 0.86 at eight or more, since opponents who chain-shoot
    land a smaller share), so a fighter whose exposure comes mostly from
    high-attempt fights reads slightly stronger (about -0.3 z for a record
    built entirely from 8+ attempt fights) and a record of single-attempt
    fights slightly weaker (about +0.4 z); (f) opponent/era adjustment removes most but not all era
    drift: pre-2016 rows still read stronger (distance strong-flag share
    26.7% in 2006-10 vs 10.5% in 2021-26), so historical comparisons need
    their own era control. Clinch is the weakest area on evidence as well as
    construct validity: its held-out persistence on modern careers is 0.34
    log-lik per 1k attempts, 0.11 once next-fight attempts are controlled.

    fighter_name may also be a fighter_url or its id (see
    resolve_fighter_url). Raises ValueError if the fighter has no fights in
    df (before as_of), or if the name belongs to more than one fighter.
    """
    # Resolve the name on the FULL df: before as_of the fighter may have
    # fought under a different name (see resolve_fighter_url).
    fighter_url = resolve_fighter_url(df, fighter_name)
    df_scoped = df
    if as_of is not None:
        df_scoped = df[pd.to_datetime(df['event_date']) < pd.to_datetime(as_of)]

    has_fights = fighter_url is not None and (df_scoped[_URL_COLS] == fighter_url).any(axis=None)
    if not has_fights:
        raise ValueError(f"No fights found for fighter '{fighter_name}'"
                         + (f" before {pd.to_datetime(as_of).date()}" if as_of is not None else ""))

    population = _defensive_vulnerability_population(df_scoped)
    return _score_defensive_vulnerability(population, fighter_url, fighter_name)


'''15. Fighter trajectory (declining / stable / improving)'''

TRAJECTORY_RATIO_METRICS = {
    # metric_name: (own_landed_col, own_attempted_col, is_defence)
    'striking_accuracy': ('sig_strikes_landed', 'sig_strikes_attempted', False),
    'striking_defence': ('_opp_sig_avoided', 'opponent_sig_strikes_attempted', True),
    'grappling_accuracy': ('td_landed', 'td_attempted', False),
    'grappling_defence': ('_opp_td_avoided', 'opponent_td_attempted', True),
}


def _build_fight_long_format(df):
    """One row per fighter-per-fight, both sides, carrying only the raw
    (non-cumulative) columns a trajectory computation needs. Distinct from
    create_fighter_career_dataset: that function is built for one named
    fighter at a time (used throughout this file for profile/similarity
    work); this melts the WHOLE roster in one pass so trajectory can be
    computed for every fighter at once via groupby, not a per-name loop.

    `opponent_quality_score` here is `quality_score_fighter_{opp}` -- the
    OTHER side's own quality_score column. Verified directly against
    ude_points_algorithm.py's scoring loop (the line
    `df.at[index, f'quality_score_{opponent_col}'] = round(oq_quality, 6)`,
    where oq_quality is computed FROM that same opponent_col side's own
    pre-fight record): quality_score_fighter_1 is fighter_1's OWN
    accomplishment-based rating, not a rating of whoever fighter_1 fought.
    So from fighter_1's row, fighter_1's own quality is quality_score_fighter_1
    and the actual in-fight opponent's quality is quality_score_fighter_2 --
    matching the intuitive column names, not inverted. Cross-checked against
    Islam Makhachev's real fight history: his own quality_score climbs
    steadily with his career regardless of opponent, while his
    opponent_quality_score correctly tracks per-fight opponent difficulty
    (e.g. lower for Renato Moicano than for Volkanovski or Della Maddalena).
    """
    df = with_one_name_per_fighter(df)  # group by fighter, not by name string
    def side(me, opp):
        return pd.DataFrame({
            'fighter': df[f'fighter_{me}'], 'fighter_url': df[f'fighter_url_fighter_{me}'],
            'opponent': df[f'fighter_{opp}'],
            'event_date': df['event_date'], 'weight_class_cleaned': df['weight_class_cleaned'],
            'is_title_bout': df['is_title_bout'], 'is_champion': df[f'is_champion_fighter_{me}'],
            'fight_result': df[f'fight_result_fighter_{me}'],
            'pdi_margin': df[f'pdi_margin_fighter_{me}'],
            'sig_strikes_landed': df[f'sig_strikes_landed_fighter_{me}'],
            'sig_strikes_attempted': df[f'sig_strikes_attempted_fighter_{me}'],
            'td_landed': df[f'td_landed_fighter_{me}'],
            'td_attempted': df[f'td_attempted_fighter_{me}'],
            'opponent_sig_strikes_landed': df[f'sig_strikes_landed_fighter_{opp}'],
            'opponent_sig_strikes_attempted': df[f'sig_strikes_attempted_fighter_{opp}'],
            'opponent_td_landed': df[f'td_landed_fighter_{opp}'],
            'opponent_td_attempted': df[f'td_attempted_fighter_{opp}'],
            'opponent_quality_score': df[f'quality_score_fighter_{opp}'],
            'fight_row': df.index, 'fight_url': df['fight_url'],
        })

    long = pd.concat([side('1', '2'), side('2', '1')], ignore_index=True)
    long['event_date'] = pd.to_datetime(long['event_date'])
    long['_opp_sig_avoided'] = (long['opponent_sig_strikes_attempted'] - long['opponent_sig_strikes_landed']).clip(lower=0)
    long['_opp_td_avoided'] = (long['opponent_td_attempted'] - long['opponent_td_landed']).clip(lower=0)
    return long


def calculate_fighter_trajectory(df, trailing_n=3, min_baseline_fights=5, min_attempts=5, min_next_fights=1):
    """
    For EVERY fighter in df at once (vectorized via groupby, not a per-name
    loop), computes whether they were declining, stable, or improving
    entering each of their fights -- built to answer "was fighter X past
    their best when they took this fight," a question no existing column
    in this project can answer (dynamic_*/career_*/phase_* columns are all
    cumulative, all-history-to-date averages with no recency weighting;
    confirmed by reading ude_points_feature_engineering_pipeline.py,
    ude_points_utils.py, and ude_points_algorithm.py in full).

    Method: trailing-N-fight window vs. a non-overlapping baseline of
    everything before that window. gap = trailing - baseline; negative on
    an output measure means declining, positive means improving. Both
    windows are computed using ONLY fights strictly before the fight in
    question (never including it), so the gap at any given fight describes
    what the fighter looked like ENTERING it -- this can be read at any
    point in a career, not just a fighter's most recent fight.

    What this does NOT tell you, and a mistake already made with it once
    (2026-09-07, corrected): a positive/flat gap entering a fight a fighter
    then LOST only means they weren't declining walking in -- it says
    nothing about whether that loss itself started a decline. That is a
    separate, forward-looking claim, and checking it requires the
    fighter's NEXT fight's gap (the loss becomes part of that next
    trailing window) -- which may not exist in the data yet. Don't
    describe a loss as "just one bad night, nothing's wrong" from the
    entering-gap alone; that reads the window's INPUT boundary (fights
    before) as if it were an OUTPUT claim (what happened after). State
    only what the window actually covers, and say explicitly when the
    stronger, forward-looking claim is unverified because no next fight
    exists yet -- or better, check the `fights_after`/
    `next_fight_data_sufficient` columns below rather than relying on
    remembering to ask: they turn this exact caveat into something a
    caller can filter/assert on directly instead of having to know to
    look for it.

    Reported as five separate, named dimensions rather than one blended
    "form score" (per this project's general preference for transparent
    multi-column reporting over a hand-tuned composite for non-UDE-Points
    content): `pdi_margin` (the existing 5-phase dominance index, not
    reinvented here), striking accuracy/defence, grappling (takedown)
    accuracy/defence -- the latter four computed as sum(landed)/sum(attempted)
    over each window (matching add_dynamic_strike_accuracy/add_dynamic_td_accuracy's
    own cumulative-ratio convention exactly, just windowed instead of
    career-long), not a mean of per-fight ratios, so one low-volume fight
    can't swing the window average the way it would under a naive mean.
    `opponent_quality_score` is included as CONTEXT, not a decline signal
    itself -- a real output drop against much tougher recent opposition
    isn't the same claim as a drop against similar-quality opposition, and
    this lets a caller tell the two apart rather than conflating them.

    Validated (2026-09-07) against 8 fighters with well-documented
    trajectories: correctly flags Anderson Silva's decline a full year
    before his first loss to Weidman, and Israel Adesanya's decline
    starting mid-2021 (both in pdi_margin and striking_defence,
    independently) well before it became final in his title loss. Correctly
    shows NO decline signal for Islam Makhachev and Merab Dvalishvili
    (still-active, undefeated-or-near-it fighters) across every dimension.

    PREDICTIVE POWER IS WEAK -- READ BEFORE CLAIMING THIS "PREDICTS" A
    RESULT. The above face-validity check only confirms the gap matches
    known narratives in hindsight, on ~10 hand-picked fighters. A separate
    systematic backtest (2026-09-08, `content_research/fighter_trajectory/backtest.py`,
    ~4,800-4,900 fighter-fights with a valid gap, both a continuous
    pdi_margin-outcome OLS and a win/loss logistic model, each controlling
    for the real opponent's quality in that specific fight) found:
    - `pdi_margin_gap`, the headline metric, does NOT significantly predict
      win/loss (p=0.247) and the win-rate spread across quintiles is
      nearly flat (49.1% bottom to 50.1% top). It has only a weak,
      barely-significant relationship with continuous performance
      (p=0.037). Don't describe it as predicting outcomes.
    - `striking_defence_gap` is the ONLY dimension with real, robust
      signal in both models (win/loss p=0.019, odds ratio 2.03; continuous
      p=0.012) -- but even its real-world effect size is modest: comparing
      a fighter at the 10th vs. 90th percentile of this metric predicts
      only a 47.0% vs. 51.3% win rate (+4.3 points), not a decisive edge.
    - `grappling_defence_gap` is marginal on the continuous outcome
      (p=0.039) but NOT significant on win/loss (p=0.326); its bucketed
      win rates are noisy and non-monotonic. Don't lean on it alone.
    - `striking_accuracy_gap` and `grappling_accuracy_gap` show NO
      significant relationship with either outcome (p=0.30-0.49 across
      both models for both), and both have the WRONG-signed coefficient
      (higher recent accuracy predicting a slightly lower win rate) --
      a clean null result, not even a weak positive one.
    - Every R^2 here is tiny (1.3%-1.5%): these gaps explain almost none
      of what actually determines a fight's outcome, which is expected
      (opponent quality, styles, and variance dominate) but means the
      honest framing throughout this function's use is "a small,
      detectable signal in one dimension," not "a reliable predictor."

    WHICH METRIC FOR WHICH USE CASE (2026-09-08) -- don't default to
    `pdi_margin_gap` just because it's the headline/first-listed one:
    - Describing a KNOWN fight or resume in hindsight (e.g. "was this
      champion's title-shot form declining," a Silva/Adesanya-style
      retrospective, explaining a specific already-fought fight): use
      `pdi_margin_gap` as the primary signal. It's the composite that
      best matches known real-world narratives, and reporting all five
      dimensions alongside it still surfaces the specific story (e.g.
      Volkanovski's output was fine, only his defense eroded) -- that
      texture is lost if only one column is ever looked at.
    - Making a claim about a NOT-YET-DETERMINED future fight (an actual
      forward-looking prediction): use `striking_defence_gap`. It is the
      ONLY dimension the backtest above shows has real, robust predictive
      power in both models. `pdi_margin_gap` does not significantly
      predict win/loss (p=0.247) and should not anchor a forward-looking
      claim, even though it's the more narratively useful signal for
      hindsight description.
    Neither use case licenses overclaiming: `pdi_margin_gap` is a
    retrospective-narrative signal, not a predictor; `striking_defence_gap`
    is a real but modest predictor (a 4.3-point win-rate edge at the
    extremes), not a decisive one.

    Args:
    - df (pd.DataFrame): The full two-sided fight dataset.
    - trailing_n (int): Size of the "recent form" window, in fights.
      Default 3.
    - min_baseline_fights (int): Minimum number of fights required in the
      baseline window before a gap is reported at all; below this, gap is
      NaN. Default 5. Exists because a baseline built on only 1-4 fights
      is unreliable -- found via a real case: Jose Aldo's first computed
      gap (2013-08, only 4 baseline fights) was a wild -2.65, an artifact
      of too little history, not a real signal.
    - min_attempts (int): For the four ratio metrics only (striking/grappling
      accuracy/defence) -- minimum attempted-volume required in a window
      before that window's value is reported; below it, NaN, independently
      for trailing and baseline (so a solid baseline with too little recent
      volume still shows baseline but not trailing/gap, and vice versa).
      Default 5. Exists because fight-count alone doesn't guarantee real
      volume: a pure striker can clear min_baseline_fights on fight count
      while having thrown only 1-2 takedowns total -- found via a real
      case, Carlos Ulberg's grappling_accuracy_gap of -0.75 and Sean
      Strickland's of -0.64 were both built on a single career takedown
      attempt in the trailing window, not a real trend (Strickland's
      grappling_DEFENCE gap over the same stretch, by contrast, was backed
      by real volume -- 16 attempts faced trailing vs. 61 baseline -- and
      is a real signal).
    - min_next_fights (int): Threshold for `next_fight_data_sufficient`
      (see Returns) -- how many fights must exist AFTER a given fight
      before a forward-looking claim about that fight's aftermath (e.g.
      "did this loss start a decline") is considered checkable. Default 1.
      Added (2026-09-08) specifically so that question doesn't depend on a
      caller remembering the "What this does NOT tell you" caveat above --
      `fights_after`/`next_fight_data_sufficient` make it a checkable field
      instead of a remembered rule.

    Returns:
    - pd.DataFrame, one row per fighter-per-fight (long format, both sides
      of every fight): fighter, opponent, event_date, weight_class_cleaned,
      is_title_bout, is_champion, fight_result, fight_row, and for each of
      pdi_margin/striking_accuracy/striking_defence/grappling_accuracy/
      grappling_defence/opponent_quality_score: `{metric}_trailing{n}`,
      `{metric}_baseline`, `{metric}_gap`. Also `fights_after` (int -- how
      many MORE fights this fighter has in df after this one; 0 for a
      fighter's most recent fight) and `next_fight_data_sufficient` (bool
      -- `fights_after >= min_next_fights`). A forward-looking claim about
      what a fight's outcome did to a fighter (as opposed to what their
      form looked like entering it) should only be made where this is True.
    """
    long = _build_fight_long_format(df)
    long = long.sort_values(['fighter', 'event_date'], kind='mergesort').reset_index(drop=True)
    grp = long.groupby('fighter', sort=False)

    baseline_fight_count = (grp.cumcount() - trailing_n).clip(lower=0)
    long['fights_after'] = grp.cumcount(ascending=False)
    long['next_fight_data_sufficient'] = long['fights_after'] >= min_next_fights

    def _mean_trailing_baseline(col):
        trailing = grp[col].transform(lambda s: s.shift(1).rolling(trailing_n).mean())
        baseline = grp[col].transform(lambda s: s.shift(trailing_n + 1).expanding().mean())
        return trailing, baseline

    def _ratio_trailing_baseline(landed_col, attempted_col):
        landed_trailing = grp[landed_col].transform(lambda s: s.shift(1).rolling(trailing_n).sum())
        attempted_trailing = grp[attempted_col].transform(lambda s: s.shift(1).rolling(trailing_n).sum())
        landed_baseline = grp[landed_col].transform(lambda s: s.shift(trailing_n + 1).expanding().sum())
        attempted_baseline = grp[attempted_col].transform(lambda s: s.shift(trailing_n + 1).expanding().sum())
        trailing = (landed_trailing / attempted_trailing).mask(attempted_trailing < min_attempts)
        baseline = (landed_baseline / attempted_baseline).mask(attempted_baseline < min_attempts)
        return trailing, baseline

    for col in ['pdi_margin', 'opponent_quality_score']:
        trailing, baseline = _mean_trailing_baseline(col)
        gap = (trailing - baseline).mask(baseline_fight_count < min_baseline_fights)
        long[f'{col}_trailing{trailing_n}'] = trailing
        long[f'{col}_baseline'] = baseline.mask(baseline_fight_count < min_baseline_fights)
        long[f'{col}_gap'] = gap

    for name, (landed_col, attempted_col, _is_defence) in TRAJECTORY_RATIO_METRICS.items():
        trailing, baseline = _ratio_trailing_baseline(landed_col, attempted_col)
        gap = (trailing - baseline).mask(baseline_fight_count < min_baseline_fights)
        long[f'{name}_trailing{trailing_n}'] = trailing
        long[f'{name}_baseline'] = baseline.mask(baseline_fight_count < min_baseline_fights)
        long[f'{name}_gap'] = gap

    keep = ['fighter', 'opponent', 'event_date', 'weight_class_cleaned', 'is_title_bout',
            'is_champion', 'fight_result', 'fight_row', 'fight_url',
            'fights_after', 'next_fight_data_sufficient']
    metric_cols = [c for c in long.columns if c.endswith(('_trailing' + str(trailing_n), '_baseline', '_gap'))]
    return long[keep + metric_cols]


def current_trajectory_snapshot(df, fighter_names=None, trailing_n=3, min_baseline_fights=5, min_attempts=5):
    """
    "As of right now" trajectory reading for one or more fighters -- unlike
    calculate_fighter_trajectory's per-historical-fight gap (which always
    excludes the fight it's reported on), this uses a fighter's most recent
    trailing_n fights AS the trailing window (including their latest
    fight) against everything before it as baseline, answering "is this
    fighter, at this moment, showing decline/stability/improvement" rather
    than "were they declining entering some past fight."

    See calculate_fighter_trajectory's "What this does NOT tell you" note
    -- same caveat applies here for any fighter whose most recent fight
    was a loss: a positive/flat gap describes their form entering that
    loss, not what the loss did to them. This function's own as_of_date
    IS necessarily their latest fight, so there is by definition no next
    fight yet to check that forward-looking question against.

    Args:
    - df (pd.DataFrame): The full two-sided fight dataset.
    - fighter_names (list of str or None): Fighters to check. None (default)
      checks every fighter in df with enough fights to qualify.
    - trailing_n, min_baseline_fights, min_attempts: same meaning as
      calculate_fighter_trajectory. A fighter with fewer than
      trailing_n + min_baseline_fights total fights is skipped (insufficient
      history for a baseline at all); the four ratio metrics are additionally
      NaN, independently for trailing/baseline, wherever that window's
      attempted-volume is below min_attempts.

    Returns:
    - pd.DataFrame, one row per qualifying fighter: fighter, as_of_date
      (their most recent fight), last_opponent, and the same
      {metric}_trailing{n}/{metric}_baseline/{metric}_gap columns as
      calculate_fighter_trajectory, sorted by pdi_margin_gap ascending
      (biggest apparent decline first).
    """
    long = _build_fight_long_format(df)
    long = long.sort_values(['fighter', 'event_date'], kind='mergesort')
    if fighter_names is not None:
        # Match by fighter_url, so any name a fighter has used finds them.
        urls = {resolve_fighter_url(df, name) for name in fighter_names}
        long = long[long['fighter_url'].isin(urls)]

    rows = []
    for fighter, g in long.groupby('fighter', sort=False):
        g = g.reset_index(drop=True)
        n_fights = len(g)
        if n_fights < trailing_n + min_baseline_fights:
            continue
        trailing_slice = g.iloc[n_fights - trailing_n:]
        baseline_slice = g.iloc[:n_fights - trailing_n]

        row = {'fighter': fighter, 'as_of_date': g.iloc[-1]['event_date'], 'last_opponent': g.iloc[-1]['opponent'],
               'last_fight_url': g.iloc[-1]['fight_url']}
        for col in ['pdi_margin', 'opponent_quality_score']:
            row[f'{col}_trailing{trailing_n}'] = trailing_slice[col].mean()
            row[f'{col}_baseline'] = baseline_slice[col].mean()
            row[f'{col}_gap'] = trailing_slice[col].mean() - baseline_slice[col].mean()
        for name, (landed_col, attempted_col, _is_defence) in TRAJECTORY_RATIO_METRICS.items():
            t_attempts, b_attempts = trailing_slice[attempted_col].sum(), baseline_slice[attempted_col].sum()
            t_ratio = trailing_slice[landed_col].sum() / t_attempts if t_attempts >= min_attempts else np.nan
            b_ratio = baseline_slice[landed_col].sum() / b_attempts if b_attempts >= min_attempts else np.nan
            row[f'{name}_trailing{trailing_n}'] = t_ratio
            row[f'{name}_baseline'] = b_ratio
            row[f'{name}_gap'] = t_ratio - b_ratio
        rows.append(row)

    return pd.DataFrame(rows).sort_values('pdi_margin_gap', ascending=True).reset_index(drop=True)


'''16. Fighter style table (one row per fighter, current state)'''

# A stored snapshot of every fighter's style, weak spots and where he tries to
# fight, AFTER his latest UFC fight. Built from the three functions above, so
# every value equals a direct call. It answers "who is this fighter now" for
# many fighters at once; any question about a PAST fight must still call the
# functions with as_of=<fight date>, because this table includes later fights.
# Rebuilt by run_refresh.py every time current_df.csv is; load it only through
# load_fighter_style_table, which refuses a table built from a different dataset.

FIGHTER_STYLE_TABLE_CSV = 'fighter_style_table.csv'

# Where a fighter tries to fight, read from generate_fighter_profile.
STYLE_TABLE_PREFERENCE_COLUMNS = [
    'dynamic_td_attempt_rate',                    # takedown attempts per 15 min
    'dynamic_ctrl_time_share',                    # share of cage time in control
    'dynamic_distance_strikes_share',             # share of own strikes thrown at range
    'dynamic_clinch_strikes_share',               # ... in the clinch
    'dynamic_ground_strikes_share',               # ... on the ground
    'dynamic_sub_attempts_per_control_minute',
    'dynamic_ground_strikes_per_control_minute',
]
STYLE_TABLE_VULNERABILITY_FIELDS = {
    'vulnerability_ratio': 'ratio', 'vulnerability_z': 'z', 'vulnerability_label': 'label',
    'attempts_faced': 'attempts_faced', 'fights_with_exposure': 'fights',
}


def build_fighter_style_table(df):
    """
    One row per fighter_url: identity, archetype scores and label
    (classify_fighter_archetype), the six-area weak-spot vector
    (assess_defensive_vulnerability, spread wide as <area>_ratio/_z/_label/
    _attempts_faced/_fights), and the preference columns above
    (generate_fighter_profile). source_max_event_date/source_row_count
    record which dataset it was built from.
    """
    # Weak-spot population is the same for every fighter: build it once.
    population = _defensive_vulnerability_population(df)
    named = with_one_name_per_fighter(df)
    long = pd.concat([
        named[['fight_url', 'event_date', f'fighter_url_fighter_{s}']]
        .rename(columns={f'fighter_url_fighter_{s}': 'fighter_url'}) for s in ('1', '2')])
    long = long.sort_values(['fighter_url', 'event_date', 'fight_url'], kind='mergesort')
    last = long.groupby('fighter_url').agg(last_fight_date=('event_date', 'last'),
                                           last_fight_url=('fight_url', 'last'),
                                           ufc_fights=('fight_url', 'size'))

    rows = []
    for url, info in last.iterrows():
        arche = classify_fighter_archetype(df, url).iloc[0]
        prof = generate_fighter_profile(df, url).iloc[0]
        vuln = _score_defensive_vulnerability(population, url, arche['fighter'])
        row = {'fighter': arche['fighter'], 'fighter_url': url,
               'weight_class_cleaned': arche['weight_class_cleaned'],
               'last_fight_date': info['last_fight_date'], 'last_fight_url': info['last_fight_url'],
               'ufc_fights': info['ufc_fights']}
        for col in ['grappling_orientation', 'ground_game_style', 'striking_style', 'archetype_label',
                    'ground_strikes_per_control_minute_max_fight_share',
                    'sub_attempts_per_control_minute_max_fight_share']:
            row[col] = arche[col]
        for _, v in vuln.iterrows():
            for src, short in STYLE_TABLE_VULNERABILITY_FIELDS.items():
                row[f"{v['area']}_{short}"] = v[src]
        for col in STYLE_TABLE_PREFERENCE_COLUMNS:
            row[col] = prof[col]
        rows.append(row)

    table = pd.DataFrame(rows)
    table['source_max_event_date'] = str(df['event_date'].max())
    table['source_row_count'] = len(df)
    return table.sort_values('fighter_url').reset_index(drop=True)


def load_fighter_style_table(df, path=FIGHTER_STYLE_TABLE_CSV):
    """
    Read the stored style table, refusing it when it was built from a
    different dataset than df (latest event date or row count differ):
    rebuild with build_fighter_style_table instead of using stale rows.
    """
    table = pd.read_csv(path, low_memory=False)
    built_from = (str(table['source_max_event_date'].iloc[0]), int(table['source_row_count'].iloc[0]))
    current = (str(df['event_date'].max()), len(df))
    if built_from != current:
        raise ValueError(f"{path} was built from a dataset ending {built_from[0]} with {built_from[1]} rows, "
                         f"but this one ends {current[0]} with {current[1]} rows -- rebuild it with "
                         "build_fighter_style_table.")
    return table
