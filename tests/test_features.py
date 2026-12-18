import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import LineString, Point, box

from road_risk_features import count_crashes, crash_rates, exposure, hourly_features, load_marketplace_files, to_h3, to_zones


def hours(default, **at):
  values = [default] * 24
  for hour, value in at.items():
    values[int(hour[1:])] = value
  return values


def segments():
  # one mile of road along the equator: half in zone A, half in zone B
  mile = 1609.344 / 111319.49
  g = gpd.GeoDataFrame({'segment_id': [1], 'aadt': [1000], 'length_miles': [1.0], 'road_class': ['interstate']},
                       geometry=[LineString([(0, 0.001), (mile, 0.001)])], crs='EPSG:4326')
  zones = gpd.GeoDataFrame({'zone': ['A', 'B']}, geometry=[box(-1, -1, mile / 2, 1), box(mile / 2, -1, 1, 1)], crs='EPSG:4326')
  return exposure(g), zones


def test_exposure_is_volume_times_length():
  df = exposure(pd.DataFrame({'aadt': [20000], 'length_miles': [0.5]}))
  assert df['vmt_per_day'].iloc[0] == 10000


def test_exposure_rejects_bad_input():
  with pytest.raises(KeyError):
    exposure(pd.DataFrame({'aadt': [1]}))
  with pytest.raises(ValueError):
    exposure(pd.DataFrame({'aadt': [-1], 'length_miles': [1.0]}))


def test_night_share_is_weighted_by_vehicles():
  df = hourly_features(pd.DataFrame({'volume_by_hour': [hours(0, h12=90, h23=10)]}))
  assert df['night_share'].iloc[0] == pytest.approx(0.10)


def test_speed_features_skip_hours_without_a_speed():
  df = hourly_features(pd.DataFrame({
    'volume_by_hour': [hours(0, h3=10, h8=60, h12=30)],
    'median_mph_by_hour': [hours(None, h3=60, h8=20)],     # noon has vehicles but no speed
    'p85_mph_by_hour': [hours(None, h3=70, h8=30)],
    'speed_limit_mph': [65],
  }))
  r = df.iloc[0]
  assert r['free_flow_mph'] == 60
  assert r['jam_share'] == pytest.approx(60 / 70)
  assert r['over_limit_share'] == pytest.approx(10 / 70)
  assert r['speed_coverage'] == pytest.approx(0.70)


def test_no_speeds_gives_nan_not_zero():
  df = hourly_features(pd.DataFrame({'volume_by_hour': [hours(1)], 'median_mph_by_hour': [None], 'p85_mph_by_hour': [None], 'speed_limit_mph': [np.nan]}))
  assert np.isnan(df['jam_share'].iloc[0]) and np.isnan(df['over_limit_share'].iloc[0])


def test_a_segment_is_split_over_the_zones_it_crosses():
  segs, zones = segments()
  out = to_zones(segs, zones, 'zone').set_index('zone')
  assert out['vmt_per_day'].tolist() == pytest.approx([500, 500])
  assert out['freeway_vmt_share'].tolist() == [1, 1]


def test_h3_keeps_total_exposure():
  segs, _ = segments()
  assert to_h3(segs, 9)['vmt_per_day'].sum() == pytest.approx(1000)


def test_credibility_pulls_thin_territories_to_the_mean():
  t = pd.DataFrame({'zone': list('ABCD'), 'vmt_per_day': [5e6, 5e6, 5e6, 1e4]})
  out = crash_rates(t, pd.Series({'A': 10, 'B': 100, 'C': 40, 'D': 1}), 'zone', years=1).set_index('zone')
  mean = 151 / (t['vmt_per_day'].sum() * 365.25 / 1e8)
  assert out.loc['D', 'credibility'] < 0.1 < 0.8 < out.loc['A', 'credibility']
  assert abs(out.loc['D', 'rate_weighted'] - mean) < abs(out.loc['D', 'rate_raw'] - mean) / 5


def test_equal_territories_get_zero_credibility():
  t = pd.DataFrame({'zone': list('AB'), 'vmt_per_day': [1e6, 1e6]})
  assert crash_rates(t, pd.Series({'A': 5, 'B': 5}), 'zone', 1)['credibility'].tolist() == [0, 0]


def test_crashes_without_a_position_are_left_out():
  _, zones = segments()
  crashes = gpd.GeoDataFrame(geometry=[Point(0, 0), None], crs='EPSG:4326')
  assert count_crashes(crashes, zones, 'zone').to_dict() == {'A': 1}


def test_marketplace_files_join_on_the_directional_id(tmp_path):
  line = [LineString([(0, 0), (0, 0.01)])]
  week = np.tile(hours(1, h8=25), 5).tolist() + [0.0] * 48
  gpd.GeoDataFrame({'segment_id': [7], 'aadt': [48], 'aadt_by_day_hour': [week], 'length_miles': [0.7]}, geometry=line, crs=4326).to_parquet(tmp_path / 'v.parquet')
  gpd.GeoDataFrame({'dseg_id': [7], 'segment_id': [99], 'frc': [0], 'speed_limit_mph': [65], 'has_verified_speed': [False], 'weekday_median_mph': [hours(60.0)],
                    'weekday_p85_mph': [hours(75.0)]}, geometry=line, crs=4326).to_parquet(tmp_path / 's.parquet')
  out = hourly_features(exposure(load_marketplace_files(tmp_path / 's.parquet', tmp_path / 'v.parquet')))
  assert out['volume_by_hour'].iloc[0][8] == 25
  assert np.isnan(out['speed_limit_mph'].iloc[0]) and np.isnan(out['over_limit_share'].iloc[0])
  assert out['jam_share'].iloc[0] == 0
