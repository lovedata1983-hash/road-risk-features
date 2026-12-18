"""Exposure, night, speeding and congestion features per road segment."""
from __future__ import annotations

import numpy as np
import pandas as pd

NIGHT_HOURS = (22, 23, 0, 1, 2, 3, 4)  # 10 pm to 5 am local time
FREEWAY_CLASSES = ('interstate', 'freeway')


def exposure(segments: pd.DataFrame) -> pd.DataFrame:
  """Add vmt_per_day: AADT times length, the vehicle-miles driven on the segment on an average day.

  Use each road once. If your table has one row per direction, aadt must be the volume of that direction;
  a two-way AADT on both rows counts every vehicle twice.
  """
  missing = {'aadt', 'length_miles'} - set(segments.columns)
  if missing:
    raise KeyError(f'segments need the columns {sorted(missing)}')
  if (segments['aadt'] < 0).any() or (segments['length_miles'] < 0).any():
    raise ValueError('aadt and length_miles cannot be negative')
  out = segments.copy()
  out['vmt_per_day'] = out['aadt'] * out['length_miles']
  return out


def _matrix(column: pd.Series, what: str) -> np.ndarray:
  """A column of 24-value lists as a float matrix; None and missing lists become NaN."""
  rows = [np.full(24, np.nan) if v is None or (np.isscalar(v) and pd.isna(v)) else np.array([np.nan if x is None else x for x in v], dtype=float) for v in column]
  if any(len(r) != 24 for r in rows):
    raise ValueError(f'{what} needs 24 values per segment, one per local hour from 0 to 23')
  return np.vstack(rows) if rows else np.empty((0, 24))


def hourly_features(segments: pd.DataFrame, over_limit_mph: float = 5, jam_ratio: float = 0.5) -> pd.DataFrame:
  """Add the features that need hourly data. Every share is weighted by the vehicles in each weekday hour.

  Needs volume_by_hour (24 weekday volumes). Speed features are added when these columns are present:
    median_mph_by_hour   24 median speeds
    p85_mph_by_hour      24 speeds that 85% of vehicles stay at or under
    speed_limit_mph      posted limit

  night_share         share of weekday vehicles between 10 pm and 5 am
  over_limit_share    share of weekday vehicles in hours where p85 is at least over_limit_mph above the limit
  jam_share           share of weekday vehicles in hours where the median is under jam_ratio times the free-flow
                      speed. Free flow is the highest hourly median of the segment.
  speed_coverage      share of weekday vehicles in hours that have a median speed. Read the speed features only
                      where this is high: hours without a speed are left out of both sides of each share.
  """
  out = segments.copy()
  volume = np.nan_to_num(_matrix(out['volume_by_hour'], 'volume_by_hour'))
  total = volume.sum(axis=1)

  def share(mask: np.ndarray, known: np.ndarray | None = None) -> np.ndarray:
    base = total if known is None else (volume * known).sum(axis=1)
    top = (volume * (mask if known is None else mask & known)).sum(axis=1)
    return np.divide(top, base, out=np.full(len(volume), np.nan), where=base > 0)

  night = np.zeros((len(volume), 24), dtype=bool)
  night[:, list(NIGHT_HOURS)] = True
  out['night_share'] = share(night)

  if 'median_mph_by_hour' in out:
    median = _matrix(out['median_mph_by_hour'], 'median_mph_by_hour')
    known = ~np.isnan(median)
    free_flow = np.where(known.any(axis=1), np.max(np.where(known, median, -np.inf), axis=1), np.nan)[:, None]
    out['free_flow_mph'] = free_flow[:, 0]
    out['jam_share'] = share(median < jam_ratio * free_flow, known)
    out['speed_coverage'] = share(known)
  if 'p85_mph_by_hour' in out and 'speed_limit_mph' in out:
    p85 = _matrix(out['p85_mph_by_hour'], 'p85_mph_by_hour')
    limit = out['speed_limit_mph'].to_numpy(dtype=float)[:, None]
    out['over_limit_share'] = share(p85 >= limit + over_limit_mph, ~np.isnan(p85) & ~np.isnan(limit))
  return out
