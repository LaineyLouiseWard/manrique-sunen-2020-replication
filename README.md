# Reproducing Fig. 4a of Manrique-Suñén et al. (2020)

This repository recomputes Fig. 4a of

> Manrique-Suñén, A., N. Gonzalez-Reviriego, V. Torralba, N. Cortesi and F. J. Doblas-Reyes (2020). Choices in the
> verification of S2S forecasts and their implications for climate services. *Monthly Weather Review*, 148,
> 3995-4008. [doi:10.1175/MWR-D-20-0067.1](https://doi.org/10.1175/MWR-D-20-0067.1)

Fig. 4a shows the fair ranked probability skill score (fair RPSS) for terciles of week-2 (days 12 to 18) 2 m temperature
from ECMWF extended-range hindcasts, averaged over 35-65°N, 240-280°E, for the starts of each month of 2016. It compares
two climatologies: the calendar month (the paper's setup 5) and a 9-start running window (setup 7). The method and the
published figure are the authors'. They did not publish code; this is an independent implementation from the paper's
description.

## Method

- Forecasts: ECMWF-Ext-ENS hindcasts from the S2S database (ECMWF Data Store), 1.5° grid, daily means. Each Monday and
  Thursday start of 2016 has 20 hindcast years (1996-2015) and 11 members. The hindcasts for the 29 February 2016 start
  run from 28 February.
- Reference: ERA-Interim 2 m temperature at 00, 06, 12 and 18 UTC, interpolated by MARS to the same grid and averaged to
  daily means.
- Week 2 is the mean of days 12 to 18, where day 1 is the 0-24 h step range.
- Terciles are set separately for forecasts and observations from each setup's climatology: all starts in the calendar
  month (8 or 9 starts × 20 years), or the 9 starts centred on each start date.
- Fair RPS for three categories (Ferro 2014). The reference forecast gives each tercile one third. The fair RPSS at a
  grid point uses all forecast-observation pairs of the month, and the box value is the mean over grid points.

The paper does not state two details, which are settings in `config.toml`: how the running window behaves for the first
and last starts of 2016 (`year_end`), and whether the box mean is area-weighted (`area_weighted`).

The paper prints no table for Fig. 4a. `reference/fig4a_digitised.csv` holds its values read off the figure, by
measuring each line's position against the axis ticks; they are good to about ±0.005.

## Getting started

Needs an ECMWF account with MARS access (`~/.ecmwfapirc`), and the S2S licence accepted on the ECMWF Data Store
(key in `~/.cdsapirc`).

```bash
conda env create -f environment.yml
conda activate manrique-sunen-2020-replication
python download.py      # about 300 MB; restart-safe
python prepare.py       # week-2 means over the box -> data/week2.npz
python verify.py        # fair RPSS and RPS per month and setup -> results/fig4a.csv
python plot.py          # results/fig4a.png and results/fig4a_vs_paper.png
pytest tests
```

## Structure

| File | Contents |
| --- | --- |
| `config.toml` | Every setting, taken from the paper |
| `download.py` | Forecasts from the ECMWF Data Store, ERA-Interim from MARS |
| `prepare.py` | Week-2 means over the box |
| `scores.py` | Terciles, fair RPS and the two climatologies |
| `verify.py` | Fig. 4a values next to the published ones |
| `plot.py` | Fig. 4a in the published layout |
| `reference/fig4a_digitised.csv` | Values read off the published Fig. 4a |
| `tests/` | Fair RPS against a hand-worked case, no-skill and perfect forecasts, the running window |

## Data

Downloaded data go to `data/`, which is not tracked. The S2S data are used under the
[S2S licence](https://ecds.ecmwf.int/datasets/s2s-reforecasts), and ERA-Interim is from ECMWF.

## Licence

MIT, for the code in this repository.
