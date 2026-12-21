"""
simulate_data.py - creates FAKE survey files in the harmonised format.

Purpose: test mincer.py before the real CFPS / KLIPS / PIAAC files arrive.
The "true" returns to schooling are set below, so we can check that the
regression recovers them. NONE of these numbers are real results.

Run:  python3 simulate_data.py
Output: data_simulated/CN_CFPS.csv, KR_KLIPS.csv, DE_PIAAC.csv, KR_PIAAC.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
OUT = HERE / "data_simulated"
OUT.mkdir(exist_ok=True)

# Datasets to fake: (country, source, sample size, true return per school year)
DATASETS = [
    ("CN", "CFPS", 8000, 0.07),
    ("KR", "KLIPS", 6000, 0.08),
    ("DE", "PIAAC", 3500, 0.09),
    ("KR", "PIAAC", 3500, 0.08),
]

# Highest level -> years of schooling (simplified)
LEVEL_YEARS = {1: 9, 2: 12, 3: 12.5, 4: 15, 5: 16, 6: 18}


def simulate(country, source, n, true_return, seed):
    rng = np.random.default_rng(seed)

    age = rng.integers(18, 70, n)                 # includes people outside 25-64
    female = rng.integers(0, 2, n)
    parent_educ = np.clip(np.round(rng.normal(10, 3, n)), 0, 20)
    # Ability is unobserved in real data; partly inherited from parents
    ability = 0.4 * (parent_educ - 10) / 3 + rng.normal(0, 0.9, n)

    # Education level depends on ability and parents -> source of ability bias
    latent = 0.8 * ability + 0.25 * (parent_educ - 10) + rng.normal(0, 1, n)
    level = np.digitize(latent, [-0.8, -0.1, 0.5, 0.9, 1.7]) + 1   # 1..6
    if country == "DE":                           # many apprenticeships in DE
        level = np.where((level == 2) & (rng.random(n) < 0.6), 3, level)
    educ_years = np.vectorize(LEVEL_YEARS.get)(level).astype(float)

    exper = np.clip(age - educ_years - 6, 0, None)
    urban = (rng.random(n) < 0.6).astype(int)
    hukou = np.where(urban == 1, rng.random(n) < 0.7, rng.random(n) < 0.1).astype(int)
    region = rng.choice([f"R{i:02d}" for i in range(1, 11)], n)

    # Wage equation: true return + experience profile + ability + gaps
    log_wage = (
        2.0
        + true_return * educ_years
        + 0.04 * exper - 0.0007 * exper**2
        + 0.10 * ability                          # ability raises wages directly
        + 0.01 * parent_educ                      # family networks
        + 0.05 * (level == 5) + 0.08 * (level == 6)   # sheepskin bonus
        - 0.15 * female
        + 0.15 * urban
        + rng.normal(0, 0.45, n)
    )
    if country == "CN":
        log_wage += 0.10 * hukou
    hourly = np.exp(log_wage)

    df = pd.DataFrame({
        "country": country,
        "source": source,
        "year": 2022,
        "person_id": [f"{country}{source}{i:06d}" for i in range(n)],
        "weight": rng.uniform(0.5, 2.0, n).round(4),
        "age": age,
        "female": female,
        "employee": (rng.random(n) < 0.8).astype(int),
        "hourly_wage": hourly.round(2),
        "monthly_wage": np.nan,
        "weekly_hours": np.nan,
        "educ_years": educ_years,
        "educ_level": level,
        "urban": urban,
        "region": region,
        "hukou_urban": hukou if country == "CN" else np.nan,
        "father_educ_years": parent_educ,
        "mother_educ_years": np.clip(parent_educ - rng.integers(0, 3, n), 0, None),
        "skill_lit": np.nan,
        "skill_num": np.nan,
        "cluster_id": np.nan,
    })

    # Some people without a wage (unemployed etc.)
    df.loc[rng.random(n) < 0.05, "hourly_wage"] = 0

    if source == "PIAAC":
        # Test scores = noisy measure of ability (PIAAC scale ~ mean 270, SD 50)
        df["skill_lit"] = (270 + 50 * (0.7 * ability + 0.5 * rng.normal(0, 1, n))).round(1)
        df["skill_num"] = (265 + 50 * (0.7 * ability + 0.5 * rng.normal(0, 1, n))).round(1)
        df["region"] = np.nan                     # suppressed in public files
        df["urban"] = np.nan
    if source == "CFPS":
        # CFPS 2018 word test (0-34) and math test (0-24), noisy ability measures
        word = 20 + 6 * (0.7 * ability + 0.5 * rng.normal(0, 1, n))
        math = 12 + 5 * (0.7 * ability + 0.5 * rng.normal(0, 1, n))
        df["skill_lit"] = np.clip(np.round(word), 0, 34)
        df["skill_num"] = np.clip(np.round(math), 0, 24)
        proxy = rng.random(n) < 0.08               # proxy interviews: no test
        df.loc[proxy, ["skill_lit", "skill_num"]] = np.nan
        df["year"] = 2018
        df["cluster_id"] = rng.integers(1, 400, n)
        # CFPS case: monthly wage + hours instead of hourly wage
        hours = rng.integers(35, 60, n)
        df["monthly_wage"] = (df["hourly_wage"] * hours * 4.33).round(0)
        df["weekly_hours"] = hours
        df["hourly_wage"] = np.nan
    return df


if __name__ == "__main__":
    for i, (c, s, n, r) in enumerate(DATASETS):
        d = simulate(c, s, n, r, seed=100 + i)
        path = OUT / f"{c}_{s}.csv"
        d.to_csv(path, index=False)
        print(f"wrote {path.name}: {len(d)} rows, true return = {r:.0%} per year")
