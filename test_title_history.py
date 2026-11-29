from pathlib import Path

import pandas as pd
import pytest

from ude_points_utils import title_history


@pytest.fixture(scope='module')
def fights():
    return pd.read_csv(Path(__file__).with_name('current_df.csv'), low_memory=False)


@pytest.mark.parametrize('division, fighter, include_wec, first_day, defenses', [
    ('FW', 'Jose Aldo', False, '2010-11-20', 7),
    ('FW', 'Jose Aldo', True, '2009-11-18', 9),
    ('FW', 'Cole Escovedo', True, '2002-10-18', 1),
    ('BW', 'Dominick Cruz', False, '2010-12-16', 2),
    ('BW', 'Dominick Cruz', True, '2010-03-06', 4),
    ('BW', 'Miguel Torres', True, '2008-02-13', 3),
])
def test_first_reign_and_defenses(fights, division, fighter, include_wec, first_day, defenses):
    reigns, _ = title_history(fights, division, include_wec=include_wec)
    reign = reigns.loc[reigns['fighter'].eq(fighter)].iloc[0]
    assert reign['start'] == pd.Timestamp(first_day)
    assert reign['successful_defenses'] == defenses


def test_wec_53_is_one_acquisition_or_defense_by_scope(fights):
    for include_wec in (False, True):
        _, bouts = title_history(fights, 'BW', include_wec=include_wec, as_of='2010-12-16')
        crossover = bouts[bouts['fight_url'].str.endswith('3c8cd38d579d6fd7')]
        assert len(crossover) == 1
        assert crossover.iloc[0]['ufc_title_acquisition'] == 1
        assert bool(crossover.iloc[0]['successful_defense_fighter_1']) is include_wec
        assert bouts['event_date'].max() == pd.Timestamp('2010-12-16')
