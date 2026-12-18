"""Optional adapter: segments from your own copy of the free TomTom samples on Databricks Marketplace.

The package ships no TomTom data. scripts/tomtom_marketplace_to_geoparquet.py in
https://github.com/lovedata1983-hash/road-network-geoparquet reads your own sample tables and writes two files;
this function joins them into the columns that features.exposure() and features.hourly_features() expect.
"""
from __future__ import annotations

import pathlib

import geopandas as gpd
import numpy as np


def load_marketplace_files(speeds: str | pathlib.Path, volumes: str | pathlib.Path) -> gpd.GeoDataFrame:
  """Join road_speeds.parquet (Traffic Stats) to road_volumes.parquet (Traffic Volumes), one row per directional segment.

  The join is Traffic Volumes segment_id = Traffic Stats dseg_id. The segment_id column of Traffic Stats is a
  different key. Volumes are per direction, so each direction keeps its own AADT.
  """
  s = gpd.read_parquet(speeds)[['dseg_id', 'frc', 'speed_limit_mph', 'has_verified_speed', 'weekday_median_mph', 'weekday_p85_mph']]
  v = gpd.read_parquet(volumes)[['segment_id', 'aadt', 'aadt_by_day_hour', 'length_miles', 'geometry']]
  out = v.merge(s, left_on='segment_id', right_on='dseg_id', how='left', validate='one_to_one').drop(columns='dseg_id')

  def weekday_hours(values) -> np.ndarray | None:
    if values is None:
      return None
    week = np.concatenate([np.atleast_1d(np.asarray(x, dtype=float)) for x in values])
    if len(week) != 168:
      raise ValueError(f'expected 168 hourly values from Monday 00:00, got {len(week)}')
    return week.reshape(7, 24)[:5].mean(axis=0)

  out['volume_by_hour'] = out['aadt_by_day_hour'].map(weekday_hours)
  # a limit that was not verified is not a safe base for a speeding feature
  out['speed_limit_mph'] = out['speed_limit_mph'].where(out['has_verified_speed'].eq(True))
  return out.rename(columns={'weekday_median_mph': 'median_mph_by_hour', 'weekday_p85_mph': 'p85_mph_by_hour'}).drop(columns='aadt_by_day_hour')
