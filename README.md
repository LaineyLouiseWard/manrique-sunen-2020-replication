# Reproducing Fig. 4 of Manrique-Suñén et al. (2020)

This repository recomputes Fig. 4, and panels 1 and 3 of Fig. 2 over the Fig. 4 box, of

> Manrique-Suñén, A., N. Gonzalez-Reviriego, V. Torralba, N. Cortesi and F. J. Doblas-Reyes (2020). Choices in the
> verification of S2S forecasts and their implications for climate services. *Monthly Weather Review*, 148,
> 3995-4008. [doi:10.1175/MWR-D-20-0067.1](https://doi.org/10.1175/MWR-D-20-0067.1)

Fig. 4a shows the fair ranked probability skill score (fair RPSS) for terciles of week-2 (days 12 to 18) 2 m temperature
from ECMWF extended-range hindcasts, averaged over 35-65°N, 240-280°E, for the starts of each month of 2016; Fig. 4b shows
the fair continuous ranked probability skill score (fair CRPSS) of the same forecasts. Each panel compares
two climatologies: the calendar month (the paper's setup 5) and a 9-start running window (setup 7). The method and the
published figure are the authors'. They did not publish code; this is an independent implementation from the paper's
description.

## Result

![Fig. 4a reproduced with ERA5, published values as circles](results/fig4a_vs_paper_era5.png)

With ERA5 in place of the paper's ERA-Interim, the reproduced fair RPSS lies within 0.025 of the values read off the
published figure in every month, for both setups (mean absolute difference 0.008). The circles are those read-off
values, not data released by the authors.

![Fig. 4b reproduced with ERA5, published values as circles](results/fig4b_vs_paper_era5.png)

The reproduced fair CRPSS lies within 0.020 of the read-off values in every month, for both setups (mean absolute
difference 0.009).

Fig. 2 maps fair RPSS for April globally; panels 1 and 3 use a weekly climatology, with the 4 April start alone (20
forecast-observation pairs) and with all eight April starts (160 pairs). Over the Fig. 4 box, `results/fig2_box_era5.csv`
gives −0.37 to 0.53 across grid points for the single start and −0.06 to 0.50 for all April starts, the noisy and
smooth fields of the published panels.

## Method

- Forecasts: ECMWF-Ext-ENS hindcasts from the S2S database (ECMWF Data Store), 1.5° grid, daily means. Each Monday and
  Thursday start of 2016 has 20 hindcast years (1996-2015) and 11 members. The hindcasts for the 29 February 2016 start
  run from 28 February.
- Reference: 2 m temperature at 00, 06, 12 and 18 UTC on the same grid, averaged to daily means. The paper used
  ERA-Interim (from MARS); ERA5 (from the Copernicus Climate Data Store) can be used instead, set by `source` in
  `config.toml`. The results in `results/` are for the reference named in their file names.
- Week 2 is the mean of days 12 to 18, where day 1 is the 0-24 h step range.
- Anomalies are taken from each setup's climatological mean, separately for forecasts and observations: the mean over
  all starts in the calendar month (8 or 9 starts × 20 years), or over the 9 starts centred on each start date. Tercile
  bounds come from the month's pooled anomalies. This reading reproduces the paper's reference RPS of about 0.44 under
  both setups (the red "R" lines in Fig. 4a); bounds taken from each start's own 9-start window do not.
- Fair RPS for three categories (Ferro 2014). The reference forecast gives each tercile one third. The fair RPSS at a
  grid point uses all forecast-observation pairs of the month, and the box value is the mean over grid points.
- Weekly climatology (Fig. 2, panels 1 and 3): anomalies from each start's own 20-year mean; tercile bounds from the
  pooled anomalies of the starts scored, as for setups 5 and 7.
- Fair CRPS of the 11 members (Ferro 2014). The reference forecast is an ensemble of every observed anomaly the setup's
  climatology pools for that start (the month's, or the 9-start window's about its own mean), scored with the fair CRPS
  too. This reading reproduces the paper's reference CRPS lines in Fig. 4b, which differ between the setups.

The paper does not state two details, which are settings in `config.toml`: how the running window behaves for the first
and last starts of 2016 (`year_end`), and whether the box mean is area-weighted (`area_weighted`).

The authors did not release the values behind Fig. 4a, and the paper prints no table of them.
`reference/fig4a_digitised.csv` holds values read off the published figure by `reference/digitise_fig4a.py`, which
renders the PDF page with PyMuPDF, fixes both value axes from their tick marks, and finds each line at each month by
its colour. The readings agree with each other: fair RPSS equals 1 − fair RPS / reference RPS to within 0.004 at every
point. Treat them as good to about ±0.005. `reference/digitise_fig4b.py` reads the two fair CRPSS lines of Fig. 4b the same
way into `reference/fig4b_digitised.csv`; its red lines lie on top of each other in most months and are not read.

## Getting started

Needs the S2S licence accepted on the ECMWF Data Store (key in `~/.cdsapirc`; the same key serves the Climate Data
Store for ERA5), and MARS access (`~/.ecmwfapirc`) for ERA-Interim.

```bash
conda env create -f environment.yml
conda activate manrique-sunen-2020-replication
python download.py      # about 310 MB; restart-safe
python prepare.py       # week-2 means over the box -> data/week2_<source>.npz
python verify.py        # Fig. 4a and 4b per month and setup, Fig. 2 panels 1 and 3 over the box -> results/
python plot.py          # results/fig4[ab]_<source>.png and results/fig4[ab]_vs_paper_<source>.png
pytest tests
```

## Structure

| File | Contents |
| --- | --- |
| `config.toml` | Every setting, taken from the paper |
| `download.py` | Forecasts from the ECMWF Data Store; ERA-Interim from MARS or ERA5 from the Climate Data Store |
| `prepare.py` | Week-2 means over the box |
| `scores.py` | Terciles, fair RPS, fair CRPS and the three climatologies |
| `verify.py` | Fig. 4a and 4b values next to the published ones; Fig. 2 panels 1 and 3 over the box |
| `plot.py` | Fig. 4a and 4b in the published layout |
| `reference/digitise_fig4a.py` | Reads the values off the published Fig. 4a (`python reference/digitise_fig4a.py PAPER.pdf`) |
| `reference/fig4a_digitised.csv` | Those values |
| `reference/digitise_fig4b.py`, `reference/fig4b_digitised.csv` | The same for the fair CRPSS lines of Fig. 4b |
| `tests/` | Fair RPS and fair CRPS against hand-worked cases, no-skill and perfect forecasts, the running window, the reference RPS and CRPS |

## Data

Downloaded data go to `data/`, which is not tracked. The S2S data are used under the
[S2S licence](https://ecds.ecmwf.int/datasets/s2s-reforecasts). ERA-Interim is from ECMWF; ERA5 is from the Copernicus
Climate Change Service.

## Licence

MIT, for the code in this repository.
