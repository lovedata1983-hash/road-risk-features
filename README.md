# Road risk features for auto insurance pricing: traffic exposure by road segment and territory

Road risk features for auto insurance pricing start with traffic exposure: how many vehicle-miles are driven on each road. This Python package computes exposure per road segment from AADT (annual average daily traffic), adds night, speeding and congestion shares when you have hourly data and rolls everything up to H3 cells or ZIP codes. It also turns crash counts into rates that stay stable in small territories.

```bash
pip install git+https://github.com/lovedata1983-hash/road-risk-features.git
```

```python
import road_risk_features as rrf

segments = rrf.exposure(rrf.load_hpms('CA', 37))            # Los Angeles County, public data
crashes = rrf.load_fars([2020, 2021, 2022, 2023], state_fips=6, county_fips=37)
cells = rrf.to_h3(segments, resolution=7)
rated = rrf.crash_rates(cells[cells['vmt_per_day'] >= 1000], rrf.count_crashes(crashes), 'h3', years=4)
```

The first call downloads the county's road sections (about 4 minutes for Los Angeles County) and about 33 MB of crash data per year. Both stay in `data/raw`.

## Who is this for?

Data scientists and actuaries who price auto insurance and want road exposure next to their own claims data. Use it to:

- Compute vehicle-miles per road segment, H3 cell or ZIP code
- Add night, speeding and congestion shares from hourly data
- Turn crash counts into rates that stay stable in small territories

## What you get on real data

We ran the package on Los Angeles County, with HPMS 2024 traffic and fatal crashes from 2020 to 2023. Then we checked which method best predicts how many of the 2024 fatal crashes happened in each territory. The numbers are the sum of squared errors. Lower is better.

| Territory | Territories | One rate for the county | Raw rate per territory | Credibility-weighted rate |
|:--|--:|--:|--:|--:|
| ZIP code | 300 | 1,947 | 1,045 | **1,020** |
| H3 resolution 7 (about 2 square miles) | 1,154 | 1,261 | 976 | **953** |
| H3 resolution 8 (about 0.3 square miles) | 5,165 | 871 | 917 | **852** |

Each method is scaled to the same 2024 county total, so the test compares the split over territories only. Compare within a row, not between rows.

- **Territory history helps most in large territories.** For ZIP codes the weighted rate has 48% less error than one county rate. At resolution 8 the gain is 2%.
- **Raw rates fail when territories get small.** At resolution 8 they do worse than one rate for the whole county. The median cell there had no fatal crash in four years.
- **Credibility weighting had the lowest squared error at every size**, by a small margin over raw rates for ZIP codes. It moves each raw rate toward the county rate, further where there is little traffic. On absolute error, raw rates were 1% better at resolution 8.

These are fatal crashes, not insurance claims. Test the features on your own claims before you use them in a rating plan. The full table is in `results/la_holdout_2024.csv` and `scripts/los_angeles.py` rebuilds it.

## What data sources do insurers use for road risk features?

| Source | What it gives | What it lacks |
|:--|:--|:--|
| HPMS (Federal Highway Administration) | AADT, road class and lanes per road section, all states, free | Most local streets, any hour-of-day detail |
| FARS (National Highway Traffic Safety Administration) | Every fatal crash with place, date and hour, free | Injury and damage-only crashes |
| State crash records | Injury and damage-only crashes | One format for all states |
| Commercial traffic data | Hourly speeds and volumes per road segment, local streets included | Free access, apart from samples |
| Your own claims and telematics | The outcome you price | Roads your customers don't drive |

`load_hpms()` and `load_fars()` read the first two. Any other source works if you bring a table with the columns below.

## How do I compute traffic exposure per road segment for territory rating?

Multiply AADT by the segment length in miles. A 0.5 mile segment with 20,000 vehicles a day has 10,000 vehicle-miles a day.

```python
segments = rrf.exposure(segments)   # needs aadt and length_miles, adds vmt_per_day
```

Los Angeles County comes to 193.1 million vehicle-miles a day on HPMS roads:

| Road class | Road miles | Share of vehicle-miles |
|:--|--:|--:|
| Interstate | 310 | 28.0% |
| Principal arterial | 1,962 | 26.9% |
| Freeway | 203 | 18.1% |
| Minor arterial | 2,532 | 17.0% |
| Major collector | 3,074 | 6.9% |
| Ramp | 575 | 3.1% |

The 2024 HPMS file repeats one value, 142,966, on I-405, I-605 and most of I-710 in the county (94 miles). Caltrans counts are higher there: 267,357 on average on I-405. So exposure on those freeways is too low in this example. Check them against Caltrans counts before you price on them.

Use each road once. HPMS gives a two-way volume on a two-way road. If your table has one row per direction, each row needs the volume of its own direction. A two-way AADT on both rows counts every vehicle twice.

### Night, speeding and congestion shares

AADT has no hours, so these features need hourly data:

| Feature | Meaning | Columns needed (24 values each, local hour 0 to 23) |
|:--|:--|:--|
| `night_share` | Share of weekday vehicles between 10 pm and 5 am | `volume_by_hour` |
| `jam_share` | Share of vehicles in hours with a median speed under half of free flow | `volume_by_hour`, `median_mph_by_hour` |
| `over_limit_share` | Share of vehicles in hours where the 85th percentile speed is at least 5 mph over the limit | `volume_by_hour`, `p85_mph_by_hour`, `speed_limit_mph` |
| `speed_coverage` | Share of vehicles in hours that have a speed at all | `volume_by_hour`, `median_mph_by_hour` |

```python
segments = rrf.hourly_features(segments)   # thresholds: over_limit_mph=5, jam_ratio=0.5
```

Read the speed features next to `speed_coverage`. An hour without a speed is unknown, not safe. The speeding share describes hours on a road, not drivers.

## Using a free traffic data sample

TomTom has free samples on Databricks Marketplace with the hourly part: Traffic Stats (speeds per segment and hour) and Traffic Volumes (modeled vehicles per segment and hour). They cover sample areas such as Los Angeles. Install the listings in your own Databricks workspace, then write two files with [tomtom_marketplace_to_geoparquet.py](https://github.com/lovedata1983-hash/road-network-geoparquet/blob/main/scripts/tomtom_marketplace_to_geoparquet.py) and load them. The script needs your Databricks credentials and writes main roads only unless you raise `--max-frc`.

```python
segments = rrf.load_marketplace_files('road_speeds.parquet', 'road_volumes.parquet')
segments = rrf.hourly_features(rrf.exposure(segments))
```

The function joins the two tables on the right key (`segment_id` in Traffic Volumes equals `dseg_id` in Traffic Stats), averages Monday to Friday and keeps a speed limit only where it is verified. The tests run it on made-up rows. This repository contains no TomTom data. Your copy falls under the terms of the listing. TomTom's own notebooks for the samples are in [tomtom-data-examples](https://github.com/tomtom-international/tomtom-data-examples).

## From segments to H3 cells and ZIP codes

```python
cells = rrf.to_h3(segments, resolution=7)
zips = rrf.to_zones(segments, rrf.load_zctas(tuple(segments.total_bounds)), 'zcta')
```

Each segment is cut into pieces of at most 0.05 miles, so a long freeway section counts in every territory it crosses. The result has road miles, vehicle-miles a day, the share driven on freeways (when your table has a `road_class` column) and each hourly share weighted by vehicle-miles.

`crash_rates()` adds three columns per territory:

- `rate_raw`: crashes per 100 million vehicle-miles.
- `credibility`: between 0 and 1. How much the territory's own record counts (Buhlmann-Straub, estimated from your data).
- `rate_weighted`: the raw rate and the overall rate, mixed by credibility.

## Limits

- HPMS leaves out most local streets, so crashes there have no matching traffic. Rates in mostly residential cells are too high. Many HPMS volumes are estimates or come from earlier years.
- The 2024 crash file is NHTSA's first release for that year and can still change.
- Exposure is the 2024 traffic level for every crash year. The 2024 test therefore uses a 2024 traffic figure that was not known in 2023.
- Census ZIP Code Tabulation Areas are close to postal ZIP codes but not the same.
- Crashes are placed where they happened, not where the driver lives. A garaging address territory needs a different join.
- Territory factors can stand in for protected traits. Check your features for that and follow the rules of each state before you file anything.

## Run the tests and the example

```bash
git clone https://github.com/lovedata1983-hash/road-risk-features.git && cd road-risk-features
pip install -e ".[dev]"
pytest
python scripts/los_angeles.py
```

The code is under the Apache License 2.0. The data is US government data (see [DATA_LICENSE.md](DATA_LICENSE.md)).

## Function reference

| Name | What it does |
|:--|:--|
| `exposure` | Add `vmt_per_day` (AADT times length): the vehicle-miles driven on a segment on an average day. |
| `hourly_features` | Add night, jam and over-the-limit shares, weighted by the vehicles in each weekday hour. |
| `load_marketplace_files` | Join road_speeds.parquet (Traffic Stats) to road_volumes.parquet (Traffic Volumes), one row per directional segment. |
| `load_hpms` | Road sections with AADT for one county, from FHWA's public HPMS service. |
| `load_fars` | Fatal crashes from NHTSA's Fatality Analysis Reporting System, one row per crash. |
| `load_zctas` | Census ZIP Code Tabulation Areas (2020) that touch a box. |
| `to_h3` | Roll segments up to one row per H3 cell. |
| `to_zones` | Roll segments up to one row per polygon, for example a ZIP code area. |
| `count_crashes` | Crashes per zone, or per H3 cell when zones is left out. |
| `crash_rates` | Add crash rates per 100 million vehicle-miles, raw and credibility-weighted. |

## Documentation and related resources

- [HPMS, federal road volumes and how they are collected](https://www.fhwa.dot.gov/policyinformation/hpms.cfm)
- [FARS, the federal record of fatal crashes](https://www.nhtsa.gov/research-data/fatality-analysis-reporting-system-fars)
- [H3 documentation](https://h3geo.org/docs/)
- [TomTom example notebooks for insurance](https://github.com/tomtom-international/tomtom-data-examples/tree/main/use-cases/insurance)
- [TomTom Traffic Stats documentation](https://docs.tomtom.com/traffic-stats/documentation/product-information/introduction?utm_source=github&utm_medium=referral&utm_content=road-risk-features)
- [awesome-traffic-data: where to get traffic, crash and flow data](https://github.com/lovedata1983-hash/awesome-traffic-data)
- [explainable-territory-rating: territory factors you can explain, from road traffic features](https://github.com/lovedata1983-hash/explainable-territory-rating)
- [aadt-traffic-counts-to-roads: attach public traffic counts to road segments](https://github.com/lovedata1983-hash/aadt-traffic-counts-to-roads)
