"""
clean_piaac.py - turns the raw PIAAC Cycle 2 (2023) Public Use Files into the
team format (DATA_FORMAT.md): DE_PIAAC.csv and KR_PIAAC.csv.

Run (Mac, Terminal, inside the mincer folder):
    python3 clean_piaac.py raw_piaac/prgdeup2.csv raw_piaac/prgkorp2.csv
Output goes to data_real/ (change with --out).

-----------------------------------------------------------------------------
IMPORTANT - what the public files do NOT have (checked in the OECD list of
suppressed PUF variables, piaac-cy2-missing_variables-puf.xlsx):

  * Continuous wages (EARNHRC2, EARNMTHC2 ...) are suppressed for Germany AND
    Korea. Only the DECILE of the hourly wage is public (EARNHRDCLC2, 1..10).
  * Exact age (AGE_R) is suppressed for both. Only 5-year bands (AGEG5LFS).
  * Germany: years of schooling only as YRSQUALC2_C (categorised), Korea has
    the exact YRSQUALC2. Germany: no region (REG_TL2), Korea has it.

How we still get a log wage (the "decile -> log wage" step):
  We assume log wages are roughly normal within a country, ln w ~ N(mu, sigma).
  Then decile d covers the standard-normal interval [q_(d-1), q_d] with
  q_k = Phi^-1(k/10). Each person gets the MEAN of that interval
  (E[Z | q_(d-1) < Z < q_d]) and  ln w = mu + sigma * z.
  sigma comes from the OECD earnings dispersion (D9/D1 ratio of gross
  earnings, OECD dataset DSD_EARNINGS@DEC_I):  sigma = ln(D9/D1) / 2.563.
    DE: D9/D1 = 2.93 (avg 2022 + 2024; the 2023 value 5.9 is a series break)
        -> sigma = 0.42
    KR: D9/D1 = 3.68 (2023)                                 -> sigma = 0.51
  mu only shifts the level and does not change any coefficient.

  Consequences for the slides:
  - The return per school year scales 1:1 with sigma. If sigma were 10%
    higher, every return would be 10% higher. Say this in the Q&A.
  - What does NOT depend on sigma: how much the return FALLS from M1 to M2/M3
    in percent (ability bias), the sign/ranking of the sheepskin dummies, and
    t-statistics. These are the robust results.
  - Korea: compare PIAAC-KR with KLIPS (real wages). If both give similar
    returns, the decile method works; that is a nice validation slide.
  - Grouping into 10 deciles adds noise to the dependent variable, so
    R^2 is lower than with real wages; coefficients stay roughly unbiased.
  - The exact-wage alternative for Germany is the GESIS Scientific Use File
    ZA9009 (needs a data use agreement); not needed for this project.

Age: midpoint of the 5-year band (25-29 -> 27, ..., 60-65 -> 62). Potential
experience is therefore measured with +-2 years of error.
-----------------------------------------------------------------------------
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from statistics import NormalDist

HERE = Path(__file__).parent

# Spread of log hourly wages, from OECD D9/D1 (see header). Change here if needed.
SIGMA = {"DE": 0.42, "KR": 0.51}
MU = {"DE": np.log(20.0), "KR": np.log(15000.0)}   # level only, cancels out

COUNTRY = {276: "DE", 410: "KR"}
TEMPLATE = ["country", "source", "year", "person_id", "weight", "age", "female",
            "employee", "hourly_wage", "monthly_wage", "weekly_hours", "educ_years",
            "educ_level", "urban", "region", "hukou_urban", "father_educ_years",
            "mother_educ_years", "skill_lit", "skill_num", "cluster_id"]

# AGEG5LFS code -> age used (band midpoint, rounded down)
AGE_MID = {1: 18, 2: 22, 3: 27, 4: 32, 5: 37, 6: 42, 7: 47, 8: 52, 9: 57, 10: 62}

# Parent education J2_Q04c / J2_Q05c (1 ISCED 0-2, 2 ISCED 3-4, 3 ISCED 5-8) -> years
PARENT_YEARS = {"DE": {1: 9, 2: 12.5, 3: 16}, "KR": {1: 9, 2: 12, 3: 16}}


def decile_to_z():
    """Mean of the standard normal inside each decile interval (d = 1..10)."""
    nd = NormalDist()
    cuts = [-np.inf] + [nd.inv_cdf(k / 10) for k in range(1, 10)] + [np.inf]
    pdf = lambda x: 0.0 if np.isinf(x) else nd.pdf(x)
    # E[Z | a<Z<b] = (pdf(a) - pdf(b)) / 0.1
    return {d: (pdf(cuts[d - 1]) - pdf(cuts[d])) / 0.1 for d in range(1, 11)}


def num(s):
    """PIAAC missing codes (.v .n .d .r . V N D R, empty) -> NaN."""
    return pd.to_numeric(s, errors="coerce")


def educ_level(edcat7, vet):
    """EDCAT7_TC1 (ISCED 97) + VETC2 -> team code 1-6 (DATA_FORMAT.md)."""
    out = pd.Series(np.nan, index=edcat7.index)
    out[edcat7.isin([1, 2])] = 1                      # primary / lower secondary
    upper = edcat7.isin([3, 4])                       # upper sec / post-sec non-tertiary
    out[upper & (vet == 1)] = 3                       # vocational (Ausbildung)
    out[upper & (vet != 1)] = 2                       # general (Abitur level)
    out[edcat7 == 5] = 4                              # short tertiary (ISCED 5B)
    out[edcat7 == 6] = 5                              # bachelor
    out[edcat7 == 7] = 6                              # master / PhD
    return out


def clean(path):
    raw = pd.read_csv(path, sep=None, engine="python", dtype=str)
    raw.columns = [c.strip().upper() for c in raw.columns]
    if "EARNHRDCLC2" not in raw.columns:
        raise SystemExit(f"{path}: no EARNHRDCLC2 column. Is this a Cycle 2 (2023) file "
                         "(name ends in p2.csv)? Cycle 1 files are not supported.")
    cid = num(raw["CNTRYID"]).dropna().astype(int).unique()
    if len(cid) != 1 or cid[0] not in COUNTRY:
        raise SystemExit(f"{path}: expected Germany (276) or Korea (410), found {cid}")
    cc = COUNTRY[cid[0]]

    z = decile_to_z()
    dec = num(raw["EARNHRDCLC2"])
    log_w = MU[cc] + SIGMA[cc] * dec.map(z)

    # years of schooling: exact if public (KR), else categorised version (DE)
    yrs = num(raw["YRSQUALC2"]) if "YRSQUALC2" in raw else pd.Series(dtype=float)
    if yrs.notna().sum() == 0:
        yrs = num(raw["YRSQUALC2_C"])
        print(f"  {cc}: YRSQUALC2 suppressed -> using YRSQUALC2_C (categorised)")
    yrs = yrs.where(yrs < 90)                         # 96-99 are missing codes

    region = raw["REG_TL2"].str.strip() if "REG_TL2" in raw else pd.Series("", index=raw.index)
    region = region.where(region.str.match(r"^[A-Z]{2}\w+$", na=False))

    out = pd.DataFrame({
        "country": cc,
        "source": "PIAAC",
        "year": 2023,
        "person_id": cc + "PIAAC" + raw["SEQID"].str.strip(),
        "weight": num(raw["SPFWT0"]),
        "age": num(raw["AGEG5LFS"]).map(AGE_MID),
        "female": num(raw["GENDER_R"]).map({1: 0, 2: 1}),
        # dependent employee = employed (C2_D05 = 1) AND employee (D2_Q04 = 1)
        "employee": ((num(raw["C2_D05"]) == 1) & (num(raw["D2_Q04"]) == 1)).astype(int),
        "hourly_wage": np.exp(log_w).round(4),
        "monthly_wage": np.nan,
        "weekly_hours": num(raw["D2_Q11_C"]).where(lambda x: x < 90),
        "educ_years": yrs,
        "educ_level": educ_level(num(raw["EDCAT7_TC1"]), num(raw["VETC2"])),
        "urban": np.nan,
        "region": region,
        "hukou_urban": np.nan,
        "father_educ_years": num(raw["J2_Q05C"]).map(PARENT_YEARS[cc]),
        "mother_educ_years": num(raw["J2_Q04C"]).map(PARENT_YEARS[cc]),
        "skill_lit": num(raw["PVLIT1"]),
        "skill_num": num(raw["PVNUM1"]),
        "cluster_id": np.nan,
    })[TEMPLATE]

    # people with no weight cannot be used (should be none)
    out = out[out["weight"] > 0]

    # quick report so you can see if something looks wrong
    s = out[(out["age"].between(25, 64)) & (out["employee"] == 1)]
    print(f"  {cc}: {len(out):,} rows, {len(s):,} employees aged 25-64, "
          f"{s['hourly_wage'].notna().sum():,} with wage decile")
    print("     mean wage decile by educ_level (should rise):",
          s.assign(d=dec).groupby("educ_level")["d"].mean().round(1).to_dict())
    return cc, out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("files", nargs="+", help="raw PUF csv files, e.g. prgdeup2.csv prgkorp2.csv")
    ap.add_argument("--out", default=str(HERE / "data_real"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(exist_ok=True)
    for f in a.files:
        cc, d = clean(f)
        target = out / f"{cc}_PIAAC.csv"
        d.to_csv(target, index=False)
        print(f"  saved {target}")


if __name__ == "__main__":
    main()
