"""
convert_klips.py - turns the KLIPS person files (Stata, eklipsNNp.dta) into
the harmonised format of DATA_FORMAT.md, so mincer.py can use it.

Run (on your own computer, the raw data stays there):
    python3 convert_klips.py raw_klips                 # waves 21-27 (2018-2024)
    python3 convert_klips.py raw_klips --waves 26      # only 2023 (= PIAAC year)
    python3 convert_klips.py raw_klips --inspect       # only show which variables were found
Output: data_real/KR_KLIPS.csv

What it does, step by step:
 1. Reads only the needed columns of each person file eklipsNNp.dta.
    KLIPS names variables p + wave + item, e.g. p270101 = wave 27, item 0101.
    Wave 1 = 1998, so survey year = 1997 + wave.
 2. Recodes "don't know / no answer" (-1 and other negative codes) to empty.
 3. Wage worker = employment type 1 (paid employee). Wage = average monthly pay
    of the main job (KRW 10,000). Hours = regular weekly hours (fixed schedule)
    or average weekly hours (no fixed schedule). -> mincer.py computes the
    HOURLY wage = monthly pay / (weekly hours * 4.33).
 4. Education: level (p__0110) + whether completed (p__0111). Not completed
    -> years of the level below. KLIPS does not split general / vocational high
    school in this item, so Korea has only the combined category 2.
 5. Parents' education is asked only once, when a person first enters the
    panel. The script reads it from ALL waves 1-27 and copies it to every
    wave of the same person (it does not change over time).
 6. Weights: cross-sectional weight of the 2018 consolidated sample (nwNNp_c),
    which exists from wave 21 on. That is why waves 21-27 are the default.
 7. Extra columns for the Heckman selection model (heckman.py):
    married (0/1), kids_u6 (number of children aged 0-6 living in the
    household, from the household file eklipsNNh.dta) and work_status
    (0 not working, 1 wage worker, 2 self-employed / family worker).
 8. KLIPS has no ability test -> skill columns stay empty (Korea's Model 3
    comes from PIAAC KR).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent

# Item numbers from the KLIPS codebook (Individual, waves 1-27)
ITEMS = {
    "female": "0101",        # 1 male, 2 female
    "age": "0107",
    "edu_level": "0110",     # 2 none ... 9 doctorate
    "edu_done": "0111",      # 1 graduated, 2 finished w/o degree, 3 dropped out, 4 attending, 5 on leave
    "region": "0121",        # province / metropolitan city of residence
    "emp_type": "0211",      # 1 paid employee, 2 self-employed, 3 unpaid family worker
    "fixed_hours": "1003",   # 1 yes, 2 no
    "avg_hours": "1004",     # weekly hours, wage workers without fixed hours
    "reg_hours": "1006",     # regular weekly hours, wage workers with fixed hours
    "monthly_pay": "1642",   # average monthly pay, KRW 10,000
    "marital": "5501",       # 1 single, 2 married, 3 separated, 4 divorced, 5 widowed
}
PARENT_ITEMS = {"father_level": "9051", "father_done": "9052",
                "mother_level": "9053", "mother_done": "9054"}

# p__0110 -> years of schooling if COMPLETED, and harmonised level (1-6)
EDU_YEARS = {2: 0, 3: 6, 4: 9, 5: 12, 6: 14, 7: 16, 8: 18, 9: 21}
EDU_YEARS_NOT_DONE = {2: 0, 3: 0, 4: 6, 5: 9, 6: 12, 7: 12, 8: 16, 9: 18}
EDU_LEVEL = {2: 1, 3: 1, 4: 1, 5: 2, 6: 4, 7: 5, 8: 6, 9: 6}
EDU_LEVEL_NOT_DONE = {2: 1, 3: 1, 4: 1, 5: 1, 6: 2, 7: 2, 8: 5, 9: 6}
# Parents (p__9051/9053): 1 none, 2 elementary, 3 middle, 4 high, 5 junior college,
# 6 university, 7 graduate school
PARENT_YEARS = {1: 0, 2: 6, 3: 9, 4: 12, 5: 14, 6: 16, 7: 18}


def stata_columns(path):
    with pd.io.stata.StataReader(path) as r:
        return list(r.variable_labels().keys())


def find(cols, wave, item):
    """Find the column for an item, e.g. wave 27 item 0101 -> 'p270101'."""
    lower = {c.lower(): c for c in cols}
    for name in (f"p{wave:02d}{item}", f"p{wave}{item}"):
        if name in lower:
            return lower[name]
    return None


def find_weight(cols, wave):
    lower = {c.lower(): c for c in cols}
    for name in (f"nw{wave:02d}p_c", f"sw{wave:02d}p_c", f"w{wave:02d}p_c", f"w{wave:02d}p"):
        if name in lower:
            return lower[name]
    return None


def read_wave(folder, wave, items, need_weight=True, inspect=False):
    path = Path(folder) / f"eklips{wave:02d}p.dta"
    if not path.exists():
        print(f"  wave {wave}: {path.name} not found, skipped")
        return None
    cols = stata_columns(path)
    found = {k: find(cols, wave, it) for k, it in items.items()}
    weight = find_weight(cols, wave) if need_weight else None
    if inspect:
        print(f"  wave {wave} ({path.name}): weight = {weight}")
        for k, c in found.items():
            print(f"     {k:12s} -> {c}")
    hh = f"hhid{wave:02d}" if f"hhid{wave:02d}" in cols else None
    use = (["pid"] + [c for c in found.values() if c] + ([weight] if weight else [])
           + ([hh] if hh and need_weight else []))
    d = pd.read_stata(path, columns=use, convert_categoricals=False)
    d = d.rename(columns={c: k for k, c in found.items() if c})
    if weight:
        d = d.rename(columns={weight: "weight"})
    if hh and hh in d:
        d = d.rename(columns={hh: "hhid"})
    for k in items:
        if k not in d:
            d[k] = np.nan
    # negative codes = don't know / no answer / not applicable
    num = d.columns.drop([c for c in ["pid", "hhid"] if c in d])
    d[num] = d[num].apply(pd.to_numeric, errors="coerce")
    d[num] = d[num].where(d[num] >= 0)
    d["wave"] = wave
    return d


def kids_under_6(folder, wave):
    """Number of household members aged 0-6 living in the household."""
    path = Path(folder) / f"eklips{wave:02d}h.dta"
    if not path.exists():
        return None
    ages = [f"h{wave:02d}{361 + i:04d}" for i in range(15)]
    live = [f"h{wave:02d}{381 + i:04d}" for i in range(15)]
    with pd.io.stata.StataReader(path) as r:
        cols = set(r.variable_labels().keys())
    use = [f"hhid{wave:02d}"] + [c for c in ages + live if c in cols]
    h = pd.read_stata(path, columns=use, convert_categoricals=False)
    h = h.dropna(subset=[f"hhid{wave:02d}"])
    n = pd.Series(0, index=h.index)
    for a, l in zip(ages, live):
        if a in h and l in h:
            n += ((h[a] >= 0) & (h[a] <= 6) & (h[l] == 1)).astype(int)
    return pd.DataFrame({"hhid": h[f"hhid{wave:02d}"].values, "wave": wave,
                         "kids_u6": n.values}).drop_duplicates(["hhid", "wave"])


def parents(folder, inspect=False):
    """Parents' education from all waves, one value per person."""
    frames = []
    for w in range(1, 28):
        d = read_wave(folder, w, PARENT_ITEMS, need_weight=False, inspect=False)
        if d is not None:
            frames.append(d)
    p = pd.concat(frames, ignore_index=True)
    out = pd.DataFrame({"pid": p["pid"]})
    for who in ["father", "mother"]:
        years = p[f"{who}_level"].map(PARENT_YEARS)
        not_done = p[f"{who}_done"].isin([2, 3, 4])          # dropped out / not finished
        years = years.where(~not_done, years - 3).clip(lower=0)
        years = years.where(p[f"{who}_done"] != 6)            # "don't know"
        out[f"{who}_educ_years"] = years
    out = out.groupby("pid").max()
    if inspect:
        print(f"  parents' education found for {out.notna().any(axis=1).sum():,} persons")
    return out


def convert(folder, waves, inspect=False):
    print("reading person files ...")
    frames = [read_wave(folder, w, ITEMS, inspect=inspect) for w in waves]
    d = pd.concat([f for f in frames if f is not None], ignore_index=True)
    par = parents(folder, inspect=inspect)
    if inspect:
        print(f"\n{len(d):,} person-waves read. Variable check (share non-missing):")
        print(d.notna().mean().round(2).to_string())
        return

    done = d["edu_done"] == 1
    d["educ_years"] = np.where(done, d["edu_level"].map(EDU_YEARS),
                               d["edu_level"].map(EDU_YEARS_NOT_DONE))
    d["educ_level"] = np.where(done, d["edu_level"].map(EDU_LEVEL),
                               d["edu_level"].map(EDU_LEVEL_NOT_DONE))
    d["hours"] = np.where(d["fixed_hours"] == 1, d["reg_hours"], d["avg_hours"])
    d["hours"] = d["hours"].where(d["hours"].between(1, 100))
    d = d.join(par, on="pid")
    kids = [k for k in (kids_under_6(folder, w) for w in waves) if k is not None]
    if kids and "hhid" in d:
        d = d.merge(pd.concat(kids), on=["hhid", "wave"], how="left")
    else:
        d["kids_u6"] = np.nan

    out = pd.DataFrame({
        "country": "KR", "source": "KLIPS", "year": 1997 + d["wave"],
        "person_id": d["pid"].astype("Int64").astype(str),
        "weight": d.get("weight", 1.0),
        "age": d["age"], "female": d["female"].map({1: 0, 2: 1}),
        "employee": (d["emp_type"] == 1).astype(float).where(d["emp_type"].notna()),
        "hourly_wage": np.nan,
        "monthly_wage": d["monthly_pay"] * 10000,          # KRW 10,000 -> KRW
        "weekly_hours": d["hours"],
        "educ_years": d["educ_years"], "educ_level": d["educ_level"],
        "urban": np.nan,
        "region": d["region"].astype("Int64").astype(str).replace("<NA>", np.nan),
        "hukou_urban": np.nan,
        "father_educ_years": d["father_educ_years"],
        "mother_educ_years": d["mother_educ_years"],
        "skill_lit": np.nan, "skill_num": np.nan, "cluster_id": np.nan,
        # extra columns for heckman.py
        "married": (d["marital"] == 2).astype(float).where(d["marital"].notna()),
        "kids_u6": d["kids_u6"],
        "work_status": d["emp_type"].map({1: 1, 2: 2, 3: 2}).fillna(0),
    })
    # mincer.py needs a positive weight for every row: people outside the
    # cross-sectional sample (no weight) are dropped here
    n = len(out)
    out = out[out["weight"] > 0]
    print(f"dropped {n - len(out):,} rows without cross-sectional weight")

    s = out[(out["employee"] == 1) & out["age"].between(25, 64)]
    print("\nCheck (wage workers 25-64):")
    print(f"  rows: {len(s):,}, persons: {s['person_id'].nunique():,}")
    print(f"  median monthly pay (KRW): {s['monthly_wage'].median():,.0f}")
    print(f"  median weekly hours: {s['weekly_hours'].median():.0f}")
    print(f"  with parents' education: {s['father_educ_years'].notna().mean():.0%}")
    a = out[out["age"].between(25, 64)]
    print("  work status 25-64 (0 none, 1 wage, 2 self):",
          a["work_status"].value_counts(normalize=True).round(2).to_dict())
    print(f"  married: {a['married'].mean():.0%}, with kids 0-6: {(a['kids_u6'] > 0).mean():.0%}")
    print("  median monthly pay by educ_level (should rise):",
          s.groupby("educ_level")["monthly_wage"].median().round(-4).to_dict())

    target = HERE / "data_real"
    target.mkdir(exist_ok=True)
    out.to_csv(target / "KR_KLIPS.csv", index=False)
    print(f"\nwrote {target / 'KR_KLIPS.csv'}: {len(out):,} rows")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", help="folder with eklipsNNp.dta files, e.g. raw_klips")
    ap.add_argument("--waves", type=int, nargs="+", default=list(range(21, 28)))
    ap.add_argument("--inspect", action="store_true")
    a = ap.parse_args()
    convert(a.folder, a.waves, a.inspect)
