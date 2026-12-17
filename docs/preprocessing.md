# Preparing real observations for TCSF

Use this guide to train on your own observations. If you already have the six input files, go to [validation](#6-validate-the-export). To try the software without weather data, run the [synthetic example](../examples/README.md).

**Reproducibility limit.** The loader defines the file formats and feature positions. The original raw files, product versions, channel and variable definitions, quality filters, interpolation rules and scaling parameters are missing. Matching array shapes alone cannot establish compatibility with the supplied weights or reproduce the reported errors. The choices below for assembling a new dataset are examples.

## 1. Select and record the sources

These are starting points for a western North Pacific dataset. Check each product's access and citation terms and record the release, download query, dates, units and missing-value flags.

| Data needed | Where to start | What to extract |
| --- | --- | --- |
| Track, storm center and wind radii | [NOAA IBTrACS](https://www.ncei.noaa.gov/products/international-best-track-archive) | Storm ID, UTC time, position and the twelve USA wind radii. |
| Infrared observations | [NOAA GridSat-B1](https://www.ncei.noaa.gov/products/gridded-geostationary-brightness-temperature) | Brightness temperature and quality information. |
| Precipitation | [NOAA CMORPH](https://www.cpc.ncep.noaa.gov/products/janowiak/cmorph_description.html) | Precipitation field, units and observation interval. |
| Atmospheric fields | [Copernicus ERA5 pressure levels](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-pressure-levels) | Selected variables, pressure levels and valid times. |

For example, use the western North Pacific subset of IBTrACS. Read the header separately from the units row in CSV exports. The [IBTrACS v04r01 column guide](https://www.ncei.noaa.gov/sites/default/files/2025-09/IBTrACS_v04r01_column_documentation.pdf) lists the USA radii in nautical miles for 34, 50 and 64 knot winds. Select them by name because the source column order differs from the model order. Keep the units consistent. The evaluation code reports errors in the units of the supplied labels.

## 2. Build the time windows

1. Group records by storm ID, sort by UTC time and resolve duplicate storm/time pairs. Decode missing-value flags before any calculation. A missing radius and an observed zero have different meanings.
2. For each candidate forecast time `t`, look up records for the **same storm** by exact timestamp. Row offsets can silently skip gaps in the track.
3. For a conservative first run, discard samples with gaps in the nine inputs, unavailable grids or any missing target. Record the number excluded by reason and threshold. This filter can change the mix of storms, especially at 64 knots.
4. Assign `year` from the UTC forecast time. The [default split](../config.json) uses 2003–2019 for training, 2020–2021 for validation and 2022–2023 for testing. Check for windows crossing split boundaries and keep storms from appearing in more than one split. The loader splits by year alone.

| Role | Index | Offset from forecast | Example in UTC |
| --- | --- | --- | --- |
| First input | `day0` | −24 h | 2022-08-01 00:00 |
| Intermediate inputs | `day1` to `day7` | −21 to −3 h in 3 h steps | 2022-08-01 03:00 to 21:00 |
| Last input | `day8` | 0 h | 2022-08-02 00:00 |
| Labels only | `day16` | +24 h | 2022-08-03 00:00 |

For each label, prefix the source field with `day16_`, for example `day16_USA_R34_NW`. The model orders quadrants **NW, NE, SW, SE** and thresholds **34, 50, 64** within each quadrant. No forecast-time input may depend on the future track or labels.

## 3. Align the grids

For each historical time, match the observation to the storm position at that time. A practical approach for a new dataset is to center a common latitude/longitude grid on the storm, with north at the top and west on the left. Handle longitude wraparound before cropping. The model treats the top-left patch as NW. It splits the main grid into quadrants internally.

Choose and record the grid spacing and extent. The default height and width are both 201. These dimensions do not specify the geographic resolution. Apply product quality flags first. For continuous fields, one option is bilinear interpolation onto the common grid. For accumulated precipitation, document the accumulation interval and use only intervals ending by the input time. Reject or explicitly handle incomplete coverage.

Fix the order and units of every channel. If you standardize, estimate each mean and standard deviation from training inputs only, handle constant channels and save the parameters for validation and testing. The active loader converts values to float32 without normalizing them.

| Dictionary | Default file under `data/` | One frame, channels first |
| --- | --- | --- |
| `main` | `img_dict.pkl` | `(2, 201, 201)` |
| `u` | `img_dict_U.pkl` | `(4, 201, 201)` |
| `v` | `img_dict_V.pkl` | `(4, 201, 201)` |
| `q` | `img_dict_Q.pkl` | `(4, 201, 201)` |

Use a unique text identifier such as `WP01_20220802T0000Z` in the main table. The same frame has key `WP01_20220802T0000Z.png` in all four dictionaries. The suffix is a key convention. No PNG files are read.

## 4. Arrange the 37 features

Each row of `auxiliary.xlsx` contains nine consecutive blocks from `day0` to `day8`. This table gives **zero-based positions in the original 37-value block** before [ObFeature.py](../ObFeature.py) rearranges them. For step `i`, add `37 * i` to each position.

| Group in the encoder | Positions in one block, in order |
| --- | --- |
| Q1 | 0, 4, 8, 15, 16, 17 |
| Q2 | 1, 5, 9, 18, 19, 20 |
| Q3 | 2, 6, 10, 21, 22, 23 |
| Q4 | 3, 7, 11, 24, 25, 26 |
| Environment | 12, 13, 14, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36 |

The code groups positions without naming the physical variables or assigning compass directions to Q1–Q4 in the auxiliary table. For a new model, document the variable, quadrant, units, source, calculation and scaling at each position. Use the same ordering for every step and split. The loader reads by position and ignores header names.

## 5. Export the six files

The following Python example starts **after** source-specific processing. It takes a forecast list and two dictionaries with UTC keys and writes the files expected by the default [configuration](../config.json). Define the following inputs first, then run the example from the project root with a new output directory.

- `forecasts` is a list of selected `(storm_id, t)` pairs. Use UTC-aware Python datetime objects for times and simple alphanumeric storm IDs.
- `history[(storm_id, time)]` holds a dictionary with a 37-value vector named `features` and four aligned arrays named `main`, `u`, `v`, `q`.
- `radii[(storm_id, time)]` holds a dictionary of the twelve observed values by source column name, such as `USA_R34_NW`.

```python
from datetime import timedelta
from pathlib import Path
import pickle

import numpy as np
import pandas as pd


def export_inputs(forecasts, history, radii, directory="data"):
    names = {"main": "img_dict.pkl", "u": "img_dict_U.pkl",
             "v": "img_dict_V.pkl", "q": "img_dict_Q.pkl"}
    caches = {name: {} for name in names}
    columns = [f"USA_R{r}_{q}" for q in ("NW", "NE", "SW", "SE")
               for r in (34, 50, 64)]
    rows, features = [], []
    for storm, t in forecasts:
        target = radii[storm, t + timedelta(hours=24)]
        row = {"year": t.year}
        blocks = []
        for i in range(9):
            time = t + timedelta(hours=3 * (i - 8))
            frame = history[storm, time]
            frame_id = f"{storm}_{time:%Y%m%dT%H%M%SZ}"
            row[f"day{i}"] = frame_id
            blocks.append(np.asarray(frame["features"], dtype=np.float32).reshape(37))
            for name, cache in caches.items():
                cache[frame_id + ".png"] = np.asarray(frame[name], dtype=np.float32)
        row.update({f"day16_{c}": target[c] for c in columns})
        rows.append(row)
        features.append(np.concatenate(blocks))

    if not rows:
        raise ValueError("No forecasts selected")
    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=False)
    pd.DataFrame(rows).to_excel(folder / "samples.xlsx", index=False)
    headers = [f"t{i}_feature{j:02d}" for i in range(9) for j in range(37)]
    pd.DataFrame(features, columns=headers).to_excel(folder / "auxiliary.xlsx", index=False)
    for name, cache in caches.items():
        with (folder / names[name]).open("wb") as handle:
            pickle.dump(cache, handle, protocol=pickle.HIGHEST_PROTOCOL)


export_inputs(forecasts, history, radii)
```

The example stops on missing keys and refuses to reuse an existing directory. Both workbooks must have a header row, identical sample order and no exported index. Keep the sample IDs in a separate audit file if needed. Adding an ID column to the auxiliary workbook changes its required width of 333.

## 6. Validate the export

Only load pickle files you trust. From the repository root, run the first command for a training dataset or the second for a test-only dataset.

```bash
python TCSF-Main.py --config config.json --check-data
python TCSF-Main.py --config config.json --mode evaluate --check-data
```

The program prints split counts and `Data validation passed` on success. Compare these counts with your sample inventory. Check at least one sample against the source records, including its first and last frame, future label time, quadrant orientation and units. Validation checks columns, row counts, numerical values, keys, shapes and required splits. It cannot detect swapped rows, wrong units, timing errors, finite missing-value codes or leakage between splits.

Keep the source manifest, feature and channel definitions, quality rules, grid settings, fitted transformations, split membership and exclusion counts with your experiment. For training and evaluation commands, return to the [README](../README.md#4-configure-your-own-run).
