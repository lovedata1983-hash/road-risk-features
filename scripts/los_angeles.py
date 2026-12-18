"""Los Angeles County worked example on public data: HPMS 2024 exposure and FARS fatal crashes 2020 to 2024.

  python scripts/los_angeles.py

Downloads about 200 MB into data/raw on the first run and writes the tables in results/.
"""
import pathlib

import numpy as np
import pandas as pd

import road_risk_features as rrf

RESULTS = pathlib.Path(__file__).resolve().parents[1] / 'results'
TRAIN, TEST = [2020, 2021, 2022, 2023], 2024

segments = rrf.exposure(rrf.load_hpms('CA', 37, 2024))
crashes = rrf.load_fars(TRAIN + [TEST], state_fips=6, county_fips=37)
zctas = rrf.load_zctas(tuple(segments.total_bounds))

by_class = segments.groupby('road_class').agg(sections=('segment_id', 'size'), road_miles=('length_miles', 'sum'), vmt_per_day=('vmt_per_day', 'sum'))
by_class['share_of_vmt'] = by_class['vmt_per_day'] / by_class['vmt_per_day'].sum()
by_class.sort_values('vmt_per_day', ascending=False).round(4).to_csv(RESULTS / 'la_exposure_by_road_class.csv')
print(by_class.sort_values('vmt_per_day', ascending=False).round(3).to_string())
print('total vehicle-miles per day', round(segments['vmt_per_day'].sum()))

per_year = crashes.groupby('year').agg(fatal_crashes=('st_case', 'size'), deaths=('fatals', 'sum'), without_position=('geometry', lambda g: g.isna().sum()))
known = crashes['hour'].between(0, 23)
per_year['night_share'] = crashes[known].groupby('year')['hour'].apply(lambda h: h.isin([22, 23, 0, 1, 2, 3, 4]).mean())
per_year.round(3).to_csv(RESULTS / 'la_fatal_crashes_by_year.csv')
print(per_year.round(3).to_string())


rows = []
for label, key, table, count in [
    ('ZIP code', 'zcta', rrf.to_zones(segments, zctas, 'zcta'), lambda c: rrf.count_crashes(c, zctas, 'zcta')),
    ('H3 resolution 7', 'h3', rrf.to_h3(segments, 7), lambda c: rrf.count_crashes(c, resolution=7)),
    ('H3 resolution 8', 'h3', rrf.to_h3(segments, 8), lambda c: rrf.count_crashes(c, resolution=8))]:
  # leave out slivers: an area with almost no measured road has no usable rate
  table = table[table['vmt_per_day'] >= 1000]
  train = rrf.crash_rates(table, count(crashes[crashes['year'].isin(TRAIN)]), key, years=len(TRAIN))
  if label == 'H3 resolution 7':
    train.round(6).to_csv(RESULTS / 'la_h3_resolution_7.csv', index=False)
  y = train[key].map(count(crashes[crashes['year'] == TEST])).fillna(0).to_numpy()
  e = train['vmt_per_day'].to_numpy() * 365.25 / 1e8
  overall = train['crashes'].sum() / (e.sum() * len(TRAIN))
  predictions = {
    'one rate for the county': overall * e,
    'raw rate per territory': train['rate_raw'].to_numpy() * e,
    'credibility-weighted rate': train['rate_weighted'].to_numpy() * e,
    'no exposure (equal per territory)': np.full(len(e), train['crashes'].sum() / len(TRAIN) / len(e)),
  }
  for name, mu in predictions.items():
    mu = mu * y.sum() / mu.sum()  # same county total, so only the split over territories is compared
    rows.append({'territory': label, 'territories': len(e), 'median_crashes_2020_2023': train['crashes'].median(), 'median_credibility': round(train['credibility'].median(), 3),
                 'method': name, 'squared_error_2024': round(((y - mu) ** 2).sum(), 1), 'absolute_error_2024': round(np.abs(y - mu).sum(), 1), 'crashes_2024': int(y.sum())})
out = pd.DataFrame(rows)
out.to_csv(RESULTS / 'la_holdout_2024.csv', index=False)
print(out.to_string(index=False))
