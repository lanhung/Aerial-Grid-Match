# Collect a separate research sample

This optional Linux pipeline selects ordinary road, bridge and river scenes in Iowa. It can create large, georeferenced intermediate files. Run it outside the repository in a fresh private working directory. Matching the published development subset does not require collecting any images.

1. Use Python 3.12 on Linux and install `collection/requirements.txt`. Create empty directories named `support`, `metadata`, `work` and `raw`.
2. Obtain an Iowa OpenStreetMap extract from [Geofabrik](https://download.geofabrik.de/north-america/us/iowa.html) and store it as `support/iowa.osm.pbf`. Observe the [OSM attribution and licensing terms](https://www.openstreetmap.org/copyright). The map is used for sampling hints only.
3. Supply `windows.json` with two keys, `dev` and `test`. Each value is an array [west, south, east, north] in degrees. Select two sufficiently large, non-overlapping Iowa areas in UTM zone 15N. Exact sampling windows, original grid-to-ID mapping and evaluation inventory are intentionally omitted. The source catalog and map extract can change.
4. Set `CODE` to the absolute path of this repository's collection folder. Run these commands in the private working directory.

```bash
python "$CODE/features.py"
python "$CODE/plan.py"
python "$CODE/catalog.py"
python "$CODE/select_sites.py"
```

Inspect the selected source list, catalog terms, separation report and available disk space before downloading. Site selection targets 100 development candidates and 250 separate evaluation candidates, plus alternative lineups. Insufficient candidate coverage will stop the process. Choose other sampling windows in a fresh working directory if needed. Selection generates new random IDs and candidate mappings.

```bash
python "$CODE/download.py"
python "$CODE/audit_raw.py"
python "$CODE/prepare.py"
```

The downloader requests short-lived asset access from Microsoft Planetary Computer and reads full four-band NAIP image tiles. Acquisition can require tens of GB. Check current service availability and terms first. The optional fresh collection pipeline has not been rerun for this code release.

The `metadata` directory contains coordinates and geometric answers. The collection layout is administrative and differs from the blinded release paths. Do not publish those folders or use folder names, source records or map hints as prediction inputs. The public matcher consumes the development ZIP described in the main README.
