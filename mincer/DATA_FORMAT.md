# Harmonised data format for the Mincer regressions

Every team member delivers **one CSV file per data source** (e.g. `CN_CFPS.csv`,
`KR_KLIPS.csv`, `DE_PIAAC.csv`, `KR_PIAAC.csv`). One row = one person.
Column names must match exactly (lower case). A column that your data does not
have stays in the file but is left **empty** (no 0, no -9, no "NA" text codes).
The script does the sample selection, winsorising, logs and experience itself:
deliver the *raw but recoded* variables, **not** a pre-filtered sample.

An empty example with the right header is in `data_template.csv`.

## Required columns

| column | type | definition |
|---|---|---|
| `country` | text | ISO-2 code: `CN`, `KR`, `DE` |
| `source` | text | `CFPS`, `KLIPS` or `PIAAC` |
| `year` | integer | survey year of the wave you use |
| `person_id` | text | person identifier from the survey |
| `weight` | number > 0 | cross-sectional person weight (CFPS: `rswt_natcs` or wave equivalent; KLIPS: cross-sectional individual weight; PIAAC: `SPFWT0`) |
| `age` | integer | age in years at interview |
| `female` | 0/1 | 1 = woman |
| `employee` | 0/1 | 1 = **dependent** employee (wage/salary earner); 0 = self-employed, family worker, farmer, unemployed, inactive |
| `educ_years` | number | years of schooling, **excluding** repeated grades. Use the survey's own years variable if it has one; otherwise convert the highest degree with the country table below |
| `educ_level` | 1-6 | highest completed level, harmonised (see below) |

## Wage columns (fill A **or** B)

| column | definition |
|---|---|
| A: `hourly_wage` | gross hourly wage from the main job, local currency, nominal |
| B: `monthly_wage` + `weekly_hours` | gross monthly earnings from the main job and usual weekly hours. Script computes `hourly = monthly / (weekly_hours * 4.33)` |

Currency does not matter: the regressions use log wages within a country, so the
coefficients are percentage returns and are directly comparable across countries.
CFPS: if only annual wage income exists, divide by 12 and put it in `monthly_wage`.

## Optional columns (fill if your survey has them)

| column | definition |
|---|---|
| `urban` | 0/1, 1 = lives in urban area (CFPS: `urban` from NBS classification) |
| `region` | text, province / Bundesland / do; used as fixed effects. Leave empty if suppressed (e.g. PIAAC public file) |
| `hukou_urban` | 0/1, **China only**: 1 = non-agricultural hukou |
| `father_educ_years` | father's years of schooling (convert from level with the same table) |
| `mother_educ_years` | mother's years of schooling |
| `skill_lit` | **Ability proxy, verbal.** PIAAC: literacy score, first plausible value (`PVLIT1`). CFPS: raw score of the **word test** (0-34) |
| `skill_num` | **Ability proxy, maths.** PIAAC: numeracy score, first plausible value (`PVNUM1`). CFPS: raw score of the **math test** (0-24) |
| `cluster_id` | text, primary sampling unit / community id for clustered SEs (CFPS: `cid`). Leave empty if none |

## Ability proxies (Model 3)

Model 3 adds a test score to control for ability. Deliver the **raw** scores; the
script standardises each to mean 0, SD 1 within your file, so different scales
(PIAAC 0-500, CFPS 0-34 / 0-24) do not matter.

| data | verbal -> `skill_lit` | maths -> `skill_num` | note |
|---|---|---|---|
| PIAAC (DE, KR) | `PVLIT1` | `PVNUM1` | both cycles |
| CFPS (CN) | word test (character recognition, 0-34) | math test (0-24) | only in waves **2010, 2014, 2018** |
| KLIPS (KR) | - | - | no test scores; Korea's Model 3 comes from PIAAC KR |

**CFPS wave: please use 2018.** It is the latest wave with the word and math tests,
and the closest in time to PIAAC Cycle 2 (2023). Waves 2012/2016/2020 use other
cognitive items that are not comparable. The test variable names differ by wave
(e.g. `wordtest`/`mathtest` with a year suffix); check the 2018 adult codebook.
People interviewed by proxy have no test score: leave those cells empty.

Caveat for the slides: the CFPS word test (Chinese characters) and PIAAC literacy
are different tests, so the **coefficient on skill** is not comparable across
countries. What we compare is how much the **return to schooling falls** when the
skill control is added.

## `educ_level` codes (harmonised, roughly ISCED 2011)

| code | label | CN example | KR example | DE example |
|---|---|---|---|---|
| 1 | Below upper secondary (ISCED 0-2) | junior high or less | middle school or less | no degree, Hauptschule/Realschule without vocational training |
| 2 | Upper secondary, general (ISCED 34) | senior high school | general high school | Abitur without further training |
| 3 | Upper secondary / post-sec, vocational (ISCED 35/45) | vocational senior high, technical school | vocational high school | **dual apprenticeship (Ausbildung)**, Berufsfachschule |
| 4 | Short-cycle tertiary (ISCED 5) | dazhuan (3-yr college) | junior college (2-3 yr) | Meister/Techniker |
| 5 | Bachelor (ISCED 6) | benke | university (4-yr) | Bachelor, Fachhochschule Diplom |
| 6 | Master / doctorate (ISCED 7-8) | master, PhD | graduate school | Master, Uni-Diplom, Staatsexamen, PhD |

Reference category in Model 4 is **2 (general upper secondary)**, so the
coefficient on 3 is the vocational premium over Abitur-level general schooling.

## Converting levels to years (only if no years variable exists)

| level | CN | KR | DE |
|---|---|---|---|
| none / primary | 0 / 6 | 0 / 6 | 4 (Grundschule only) |
| lower secondary | 9 | 9 | 9 (Hauptschule) / 10 (Realschule) |
| general upper secondary | 12 | 12 | 13 (Abitur) |
| vocational upper secondary | 12 | 12 | 10 + 2.5 = 12.5 (Realschule + Ausbildung) |
| short tertiary | 15 | 14 | 15 (Meister) |
| bachelor | 16 | 16 | 16 |
| master / PhD | 19 / 22 | 18 / 21 | 18 / 21 |

## What the script does with your file (so you do not have to)

1. Sample: age 25-64, `employee == 1`, hourly wage > 0, non-missing `educ_years`.
2. Hourly wage capped at the 1st and 99th percentile **within each file**.
3. `log_wage = ln(hourly_wage)`, `exper = age - educ_years - 6` (set to 0 if negative), `exper2 = exper^2 / 100`.
4. `parent_educ = max(father, mother)` years.
5. `skill = mean of standardised skill_lit and skill_num` (each mean 0, SD 1 within file, weighted). If only one is filled, that one is used.

## Checklist before you send the file

- [ ] Header identical to `data_template.csv`
- [ ] Missing values are empty cells (survey codes like -8, -9, 99 recoded to empty)
- [ ] `female`, `employee`, `urban`, `hukou_urban` are only 0, 1 or empty
- [ ] `weight` has no zeros or empties
- [ ] Wages are **gross** and in the main job; note in an email if only net is available
- [ ] PIAAC public file: check the codebook whether continuous earnings and exact age are available for your country. If the file only has earnings deciles or age bands, tell the team before converting; we then decide together how to handle it.
- [ ] Data stays on your own computer and the team's private channel; respect the survey's terms of use
