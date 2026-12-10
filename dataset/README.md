# Dataset

The study uses the National Soil Inventory (NSI) topsoil data of England and Wales from LandIS,
Cranfield University: https://www.landis.org.uk/data/nsitopsoil.cfm

The data are not redistributed in this repository. Obtain them from LandIS under the provider's
licence conditions.

## Files

Put the two CSV files in this folder. The code finds them by name prefix, so the names only need
to start with `NSItopsoil1` and `NSItopsoil2`. Other paths can be given with `--nsi1` and `--nsi2`.

| File | Records | Content |
|---|---|---|
| `NSItopsoil1*.csv` | 5,686 | baseline survey, sampled 1978-1987 (mostly 1979-1984) |
| `NSItopsoil2*.csv` | 2,361 | partial resampling of baseline sites, 1994-2003 |

The resampling comes from three campaigns, labelled by the code from the sample number:

| Campaign | Land use | Records |
|---|---|---|
| 1994-95 | arable and ley | 901 |
| 1996-97 | grassland | 779 |
| 2002-03 | other land uses | 600 |
| no sample | | 81 |

## Columns used

| Columns | Meaning | Unit |
|---|---|---|
| NA, MG, AL, P, K, CA, CR, MN, FE, CO, NI, CU, ZN, SR, CD, BA, PB `_ACID` | aqua-regia ("pseudo-total") element concentrations | mg/kg |
| MN, CO, NI, CU, ZN, CD, PB `_EDTA` | EDTA-extractable trace elements | mg/L |
| `EAST_NSI`, `NORTH_NSI` | site coordinates, British National Grid | m |
| `CARBON` | soil organic carbon (target SOC) | % |
| `PH` | pH (target) | |
| `P_OLSEN` | Olsen extractable P (target) | mg/L |
| `K_NITRATE`, `MG_NITRATE` | NH4NO3-extractable K and Mg (targets) | mg/L |

The other columns (identifiers, laboratory codes, sampling date, land use, texture) are not used as
model inputs.

## Conventions applied by the code

- A value of 0 in an analytical column means "not determined" and is treated as missing.
- Columns with more than 10 % missing values in the baseline survey are dropped. These are
  AS, F, HG, MO, SE, V (`_ACID`) and MO_EDTA, which were analysed only on subsets of sites.
- The analysis table holds the complete cases of the baseline survey: 5,406 of 5,686 sites with
  all 26 predictors and 5 targets.
- The NSI coordinates are published with a 1 km offset from the true locations, so they act only
  as coarse location covariates.
- The resampling is not pooled with the baseline, because several elements were measured with
  different laboratory methods. It is used only for the transfer test (Experiment 4, 1996-97
  campaign).
