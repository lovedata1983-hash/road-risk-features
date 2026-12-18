"""Roll segment features up to H3 cells or zones, and add crash rates with credibility."""
from __future__ import annotations

import geopandas as gpd
import h3
import numpy as np
import pandas as pd
import shapely

from .features import FREEWAY_CLASSES

SHARES = ('night_share', 'over_limit_share', 'jam_share')


def _pieces(segments: gpd.GeoDataFrame, step_miles: float) -> gpd.GeoDataFrame:
  """Cut each segment into equal pieces of at most step_miles and keep the midpoint of each piece.

  A long segment then counts in every territory it crosses, in proportion to its length there.
  """
  n = np.maximum(np.ceil(segments['length_miles'].to_numpy() / step_miles).astype(int), 1)
  row = np.repeat(np.arange(len(segments)), n)
  k = np.arange(len(row)) - np.repeat(np.cumsum(n) - n, n)
  points = shapely.line_interpolate_point(segments.geometry.to_numpy()[row], (k + 0.5) / n[row], normalized=True)
  part = segments.drop(columns='geometry').iloc[row].reset_index(drop=True)
  part['vmt_per_day'] = part['vmt_per_day'].to_numpy() / n[row]
  part['length_miles'] = part['length_miles'].to_numpy() / n[row]
  return gpd.GeoDataFrame(part, geometry=points, crs=segments.crs)


def _aggregate(part: pd.DataFrame, key: str) -> pd.DataFrame:
  g = part.groupby(key)
  out = g.agg(road_miles=('length_miles', 'sum'), vmt_per_day=('vmt_per_day', 'sum'))
  out['vmt_per_road_mile'] = out['vmt_per_day'] / out['road_miles']
  if 'road_class' in part:
    freeway = part['vmt_per_day'].where(part['road_class'].isin(FREEWAY_CLASSES), 0)
    out['freeway_vmt_share'] = freeway.groupby(part[key]).sum() / out['vmt_per_day']
  for col in SHARES:
    if col in part:
      weight = part['vmt_per_day'].where(part[col].notna())
      out[col] = (part[col] * weight).groupby(part[key]).sum(min_count=1) / weight.groupby(part[key]).sum(min_count=1)
  return out.reset_index()


def to_h3(segments: gpd.GeoDataFrame, resolution: int = 7, step_miles: float = 0.05) -> pd.DataFrame:
  """One row per H3 cell. Resolution 7 is about 2 square miles, resolution 8 about 0.3."""
  part = _pieces(segments.to_crs(4326), step_miles)
  part['h3'] = [h3.latlng_to_cell(y, x, resolution) for x, y in zip(part.geometry.x, part.geometry.y, strict=True)]
  return _aggregate(part, 'h3')


def to_zones(segments: gpd.GeoDataFrame, zones: gpd.GeoDataFrame, key: str, step_miles: float = 0.05) -> pd.DataFrame:
  """One row per zone polygon, for example ZIP Code Tabulation Areas. Zones must not overlap."""
  part = _pieces(segments, step_miles).to_crs(zones.crs)
  return _aggregate(gpd.sjoin(part, zones[[key, 'geometry']], predicate='within'), key)


def count_crashes(crashes: gpd.GeoDataFrame, zones: gpd.GeoDataFrame | None = None, key: str = 'h3', resolution: int = 7) -> pd.Series:
  """Crashes per zone, or per H3 cell when zones is left out. Crashes without a position are not counted."""
  placed = crashes[crashes.geometry.notna()].to_crs(4326)
  if zones is None:
    cells = [h3.latlng_to_cell(y, x, resolution) for x, y in zip(placed.geometry.x, placed.geometry.y, strict=True)]
    return pd.Series(cells, name='h3').value_counts().rename('crashes')
  return gpd.sjoin(placed, zones[[key, 'geometry']].to_crs(4326), predicate='within')[key].value_counts().rename('crashes')


def crash_rates(territories: pd.DataFrame, crashes: pd.Series, key: str, years: float) -> pd.DataFrame:
  """Add crash rates per 100 million vehicle-miles, raw and credibility-weighted.

  crashes is a count per territory over the given number of years. The weighting is Buhlmann-Straub:
    credibility = exposure / (exposure + K),   weighted rate = credibility * raw rate + (1 - credibility) * overall rate
  K is estimated from the data. When the territories differ no more than chance would make them, every credibility is 0.
  """
  out = territories.copy()
  out['crashes'] = out[key].map(crashes).fillna(0).astype(int)
  e = out['vmt_per_day'].to_numpy() * 365.25 * years / 1e8
  if (e <= 0).any():
    raise ValueError('every territory needs traffic exposure above zero')
  c = out['crashes'].to_numpy()
  raw, mean = c / e, c.sum() / e.sum()
  # variance of the true rates between territories, on top of Poisson noise (method of moments)
  between = ((e * (raw - mean) ** 2).sum() - (len(e) - 1) * mean) / (e.sum() - (e ** 2).sum() / e.sum())
  z = e / (e + mean / between) if between > 0 else np.zeros(len(e))
  out['rate_raw'] = raw
  out['credibility'] = z
  out['rate_weighted'] = z * raw + (1 - z) * mean
  return out
