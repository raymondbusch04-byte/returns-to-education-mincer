# Returns to Education: a cross-country Mincer analysis

Team project for the Labor Economics course (Nanjing University, 2026).
Team members from Germany, Korea, China and Australia compare the return to schooling
across countries with harmonised Mincer regressions on survey microdata, plus OECD
aggregates for context.

**This repository holds code, simulated test data and aggregate results only.
No real survey microdata is included** (see [Data access](#data-access)).

## What is in here

| folder | content |
|---|---|
| `mincer/` | Python code, team data format and the simulated test data |
| `mincer/mincer.py` | main analysis: sample, variables, models M1-M5, splits, tables, figures |
| `mincer/heckman.py` | Heckman selection correction (Korea, KLIPS) |
| `mincer/convert_cfps.py`, `convert_klips.py`, `clean_piaac.py` | turn each raw survey into the common team format (`DATA_FORMAT.md`) |
| `mincer/simulate_data.py`, `data_simulated/` | fake data with the same structure, so the code runs without real data |
| `mincer/output_data_real/`, `output_heckman/` | results on the real data: regression tables (`tables.md`, `tables.xlsx`), all coefficients (`results_all_coefficients.csv`), figures |
| `mincer/output_data_simulated/` | the same outputs on the fake data (test run) |
| `returns-to-education/` | OECD Education at a Glance extract (relative earnings by education, 2024) |

## Data sources and models

| dataset | country | years | wage | ability proxy |
|---|---|---|---|---|
| CFPS (China Family Panel Studies) | China | 2010-2022, 7 waves | monthly wage / weekly hours | CFPS word and math tests |
| KLIPS (Korean Labor and Income Panel Study) | Korea | waves 21-27 (2018-2024) | monthly wage / hours | none |
| PIAAC Cycle 2 public use file | Germany, Korea | 2023 | hourly earnings deciles (mapped to log wage) | literacy and numeracy scores |
| OECD Education at a Glance | DE, KR, AU (+ OECD) | 2024 | relative earnings | - |

Models: **M1** classic Mincer (schooling, experience, experience², sex, urban, region),
**M2** + parental education, **M3** + test scores (ability-bias check), **M4** degree
dummies (sheepskin effects), **M5** degrees + skills (signaling). WLS with survey
weights, robust or person-clustered SE, year fixed effects for the panels.

Headline result (return to one year of schooling, %, M1 → M2 → M3):
China CFPS 4.2 → 4.0 → 3.5, Germany PIAAC 8.1 → 7.8 → 5.9,
Korea KLIPS 7.0 → 6.7, Korea PIAAC 6.0 → 5.9 → 5.5.
Full tables: [`mincer/output_data_real/tables.md`](mincer/output_data_real/tables.md).

## Run it

```bash
python3 -m pip install pandas numpy statsmodels matplotlib openpyxl tabulate
cd mincer
python3 simulate_data.py            # create fake data (already included)
python3 mincer.py                   # test run on data_simulated/
```

With real data (kept on your own computer, never committed):

```bash
python3 convert_cfps.py "CFPS data.xlsx" "CFPS_work hours.xlsx"   # -> data_real/CN_CFPS.csv
python3 convert_klips.py raw_klips                                # -> data_real/KR_KLIPS.csv
python3 clean_piaac.py raw_piaac/prgdeup2.csv raw_piaac/prgkorp2.csv # -> data_real/DE_PIAAC.csv, KR_PIAAC.csv
python3 mincer.py --data data_real                                # -> output_data_real/
python3 heckman.py                                                # -> output_heckman/
```

See the header of each script for its exact arguments.

## Data access

The real microdata cannot be redistributed under the surveys' terms of use, so it is
excluded via `.gitignore`. Each dataset can be obtained as follows:

- **CFPS** (China Family Panel Studies, Peking University ISSS): register at the CFPS
  data platform (https://www.isss.pku.edu.cn/cfps/) and request the public release.
- **KLIPS** (Korea Labor Institute): register and download the English release
  (`eklips*.dta`) at https://www.kli.re.kr/klips_eng.
- **PIAAC Cycle 2 (2023) public use files** (OECD): direct download, no form needed,
  at https://webfs.oecd.org/piaac/index.html (Germany `prgdeup2`, Korea `prgkorp2`).
- **OECD Education at a Glance**: public, via the OECD Data Explorer / SDMX API
  (query in `returns-to-education/README.md`).

## Data citation

If you use results from this repository, please cite the underlying data:

- Institute of Social Science Survey (ISSS), Peking University. *China Family Panel Studies (CFPS)*, waves 2010-2022. https://www.isss.pku.edu.cn/cfps/
- Korea Labor Institute. *Korean Labor and Income Panel Study (KLIPS)*, waves 21-27. https://www.kli.re.kr/klips_eng
- OECD (2024). *Survey of Adult Skills (PIAAC) 2023, Public Use Files* (Germany, Korea). https://webfs.oecd.org/piaac/index.html
- OECD. *Education at a Glance database*: relative earnings of workers by educational attainment, 2024. https://data-explorer.oecd.org/

The data providers bear no responsibility for the analysis or interpretation presented here.

## How we used AI agents

Following the course's encouragement to use AI agents, the team worked with
Claude (Anthropic) as a coding and research assistant:

- **Research and design:** literature and data-source search, checking which variables
  each survey actually contains (e.g. that the PIAAC 2023 public file only has
  earnings deciles), and choosing the model sequence M1-M5.
- **Code:** the agent wrote the shared template (`mincer.py`), the converters and the
  Heckman script; team members ran them, checked the output and asked for changes.
  `DATA_FORMAT.md` was written so each country member could deliver data in one format.
- **Data handling:** raw survey files stay on the team member's own computer, and the
  converters run there. Simulated data was used to build and test the code first.
  Only aggregate results (tables, coefficients, figures) are published here.
- **Checks by humans:** codebook decisions (e.g. hukou codes, hours variables, 2012 daily
  hours in CFPS) were confirmed with the data owners in the team before use.

All economic interpretation and the final presentation are the team's own work.
