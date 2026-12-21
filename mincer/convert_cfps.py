"""
convert_cfps.py - turns the China team member's CFPS Excel file (all 7 waves) into the
harmonised format of DATA_FORMAT.md, so mincer.py can use it.

Run (on your own computer, the data must not be shared further):
    python3 convert_cfps.py "CFPS data.xlsx" "CFPS_work hours.xlsx"
    (the second file, with working hours, is optional)
Output: data_real/CN_CFPS.csv

What it does, step by step:
 1. Recode survey missing codes (-1, -2, -8, -9, 79 ...) to empty.
 2. Wage: 2012 is annual income -> divided by 12. All years are then MONTHLY
    earnings. CFPS has no working hours, so mincer.py uses log monthly
    earnings for China (noted on tables and charts).
 3. Education level: CFPS codes -> harmonised 1-6. CFPS code 4 mixes general
    and vocational senior high, so China only has the combined category 2.
 4. Parental education: asked only in 2012, 2020 and 2022. It does not change
    over time, so each person's answer is copied to all of their waves.
 5. Ability proxy: the word test (0-34) and math test (0-24) are only fully
    comparable in 2010, 2014, 2018 and 2022 (2016/2020 used shorter tests).
    Each score is standardised within its wave (mean 0, SD 1), and each person
    gets the average over all their waves with both tests. Ability is treated
    as a stable trait, so this also fills it in for the other waves.
 6. No survey weights in the file -> weight = 1 (unweighted regressions).
 7. Working hours (second file from the China team member): weekly hours, except 2012 = DAILY
    hours. For 2012 we need days per week. We do not guess: we take the
    median weekly hours of employees in 2014 divided by the median daily hours
    of employees in 2012 (= typical working days per week, about 5.5-6).
    Hours outside 1-100 per week are treated as errors. 2010 has no hours,
    so 2010 drops out of the hourly-wage regressions.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
FULL_TEST_YEARS = [2010, 2014, 2018, 2022]       # word 0-34 and math 0-24

# CFPS highest_edu -> harmonised educ_level (DATA_FORMAT.md)
EDU_LEVEL = {1: 1, 2: 1, 3: 1, 9: 1,   # illiterate, primary, junior high, never attended
             4: 2,                       # senior high / vocational (cannot be split)
             5: 4,                       # junior college (dazhuan)
             6: 5,                       # bachelor
             7: 6, 8: 6}                 # master, PhD
# Parents' level -> years (conversion table in DATA_FORMAT.md)
PARENT_YEARS = {1: 0, 2: 6, 3: 9, 4: 12, 5: 15, 6: 16, 7: 19, 8: 22}


def z(x):
    return (x - x.mean()) / x.std()


def add_hours(d, hours_xlsx):
    h = pd.read_excel(hours_xlsx)
    h["work_hours"] = h["work_hours"].where(h["work_hours"] > 0)   # -1,-2,-8,-9 -> empty
    d = d.merge(h[["pid", "year", "work_hours"]], on=["pid", "year"], how="left")
    emp = (d["employee"] == 1) & d["age"].between(25, 64)
    weekly_2014 = d.loc[emp & (d["year"] == 2014), "work_hours"].median()
    daily_2012 = d.loc[emp & (d["year"] == 2012), "work_hours"].median()
    days = weekly_2014 / daily_2012
    print(f"2012 daily -> weekly: median weekly hours 2014 = {weekly_2014:.0f}, "
          f"median daily hours 2012 = {daily_2012:.0f} -> {days:.2f} days per week")
    weekly = np.where(d["year"] == 2012, d["work_hours"] * days, d["work_hours"])
    d["weekly_hours"] = pd.Series(weekly, index=d.index).where(lambda x: x.between(1, 100))
    print("employees 25-64 with hours, by year:",
          d[emp].groupby("year")["weekly_hours"].apply(lambda x: f"{x.notna().mean():.0%}").to_dict())
    return d


def convert(xlsx, hours_xlsx=None):
    d = pd.read_excel(xlsx, sheet_name="data")
    print(f"read {len(d):,} rows, waves {sorted(d['year'].unique())}")

    # 1. Missing codes -> empty
    clean = lambda s, ok: s.where(ok(s))
    d["age"] = clean(d["age"], lambda s: s > 0)
    d["female"] = clean(d["female"], lambda s: s.isin([0, 1]))
    d["employee"] = clean(d["employee"], lambda s: s.isin([0, 1]))
    d["urban"] = clean(d["urban"], lambda s: s.isin([0, 1]))
    d["province"] = clean(d["province"], lambda s: s > 0)
    d["edu_years"] = clean(d["edu_years"], lambda s: s >= 0)
    d["wage"] = clean(d["wage"], lambda s: s > 0)
    # hukou: 1 = agricultural, 3 = non-agricultural. Code 7 (2020/22) =
    # "resident household": since the 2016 reform agricultural/non-agricultural
    # are merged. For these people we use where they live instead (urban),
    # as suggested by the China team member.
    d["hukou_urban"] = d["hukou"].map({1: 0, 3: 1})
    d.loc[d["hukou"] == 7, "hukou_urban"] = d.loc[d["hukou"] == 7, "urban"]

    d["weekly_hours"] = np.nan
    if hours_xlsx:
        d = add_hours(d, hours_xlsx)

    # 2. Wage: annual (wage_period 2) -> monthly
    d["monthly_wage"] = np.where(d["wage_period"] == 2, d["wage"] / 12, d["wage"])

    # 3. Education level
    d["educ_level"] = d["highest_edu"].map(EDU_LEVEL)

    # 4. Parents: years, then copy each person's value to all their waves
    for p in ["father", "mother"]:
        d[f"{p}_years"] = d[f"{p}_edu"].map(PARENT_YEARS)
        d[f"{p}_years"] = d.groupby("pid")[f"{p}_years"].transform("max")

    # 5. Ability proxy from comparable test waves only
    full = d["year"].isin(FULL_TEST_YEARS)
    for s, top in [("word_score", 34), ("math_score", 24)]:
        valid = d[s].between(0, top) & full
        d[s + "_z"] = d[s].where(valid).groupby(d["year"]).transform(z)
        d[s + "_z"] = d.groupby("pid")[s + "_z"].transform("mean")

    out = pd.DataFrame({
        "country": "CN", "source": "CFPS", "year": d["year"],
        "person_id": d["pid"].astype(str), "weight": 1.0,
        "age": d["age"], "female": d["female"], "employee": d["employee"],
        "hourly_wage": np.nan, "monthly_wage": d["monthly_wage"].round(2),
        "weekly_hours": d["weekly_hours"],
        "educ_years": d["edu_years"], "educ_level": d["educ_level"],
        "urban": d["urban"], "region": d["province"].astype("Int64").astype(str)
                                      .replace("<NA>", np.nan),
        "hukou_urban": d["hukou_urban"],
        "father_educ_years": d["father_years"], "mother_educ_years": d["mother_years"],
        "skill_lit": d["word_score_z"].round(4), "skill_num": d["math_score_z"].round(4),
        "cluster_id": np.nan,
    })
    target = HERE / "data_real"
    target.mkdir(exist_ok=True)
    out.to_csv(target / "CN_CFPS.csv", index=False)
    print(f"wrote {target / 'CN_CFPS.csv'}: {len(out):,} rows")


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        raise SystemExit('Usage: python3 convert_cfps.py "CFPS data.xlsx" ["CFPS_work hours.xlsx"]')
    convert(sys.argv[1], sys.argv[2] if len(sys.argv) == 3 else None)
