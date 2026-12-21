# Mincer regression template (team code)

| file | what it is |
|---|---|
| `DATA_FORMAT.md` | **For data owners:** variable names and definitions to deliver |
| `data_template.csv` | empty CSV with the exact header |
| `mincer.py` | the analysis: sample, variables, models M1-M4, splits, tables, charts |
| `clean_piaac.py` | turns raw PIAAC 2023 public files (prgdeup2.csv, prgkorp2.csv) into DE_PIAAC.csv / KR_PIAAC.csv; see its header for the wage-decile method |
| `simulate_data.py` | makes fake data so the code can be tested without real data |
| `data_simulated/` | the fake data (safe to share) |
| `output_data_simulated/` | test output: `tables.md`, `tables.xlsx`, `fig_*.png`, `results_all_coefficients.csv` |

## Run it (Mac, Terminal)

```bash
python3 -m pip install pandas statsmodels matplotlib openpyxl tabulate
cd path/to/mincer
python3 simulate_data.py        # only for the test
python3 mincer.py               # test run on fake data
```

`tabulate` is needed for the Markdown tables (`tables.md`). If you see
`ImportError: Missing optional dependency 'tabulate'`, run
`python3 -m pip install tabulate`. Tested with Python 3.12-3.14.

## With real data

China (CFPS, Excel file from the China team member, all 7 waves): convert it first:

```bash
python3 convert_cfps.py "CFPS data.xlsx"      # -> data_real/CN_CFPS.csv
```


1. Put the cleaned files (`CN_CFPS.csv`, `KR_KLIPS.csv`, `DE_PIAAC.csv`, `KR_PIAAC.csv`) in a new folder `data_real/` **on your own computer**.
2. `python3 mincer.py --data data_real`
3. Results appear in `output_data_real/`.

Real survey data must not be uploaded to shared drives or AI tools unless the
survey's terms of use allow it. Share only the output tables and charts.
