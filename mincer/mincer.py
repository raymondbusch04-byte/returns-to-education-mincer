"""
mincer.py - Returns to education: Mincer regressions for all countries at once.

Team project, Labor Economics (NJU). Reads every CSV in the data folder that
follows DATA_FORMAT.md, runs the same models on each file, and writes
comparison tables and charts.

Run:
    python3 mincer.py                      # uses data_simulated/
    python3 mincer.py --data data_real     # uses your real files
Output goes to output_<data folder name>/

Models (dependent variable: log hourly wage)
    M1  Mincer:  educ_years + exper + exper^2 + female + urban + region FE
    M2  M1 + parental education           (family background)
    M3  M2 + test score (PIAAC literacy/numeracy, CFPS word/math test)
        = proxy for ability -> ability bias
    M4  degree dummies instead of years   (sheepskin effects)
M1 is shown twice: on the full sample and on the "common sample" (people who
have all variables of M2/M3). Only the common sample lets us say that the
change from M1 to M3 comes from the controls and not from different people.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                       # draw to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

HERE = Path(__file__).parent

# ----------------------------------------------------------------------------
# 0. Settings everybody should know about
# ----------------------------------------------------------------------------
AGE_MIN, AGE_MAX = 25, 64
TRIM_LOW, TRIM_HIGH = 0.01, 0.99            # winsorise wages at 1% / 99%
WEEKS_PER_MONTH = 4.33

REQUIRED = ["country", "source", "year", "person_id", "weight", "age",
            "female", "employee", "educ_years", "educ_level"]
ALL_COLUMNS = REQUIRED + ["hourly_wage", "monthly_wage", "weekly_hours",
                          "urban", "region", "hukou_urban",
                          "father_educ_years", "mother_educ_years",
                          "skill_lit", "skill_num", "cluster_id"]

LEVEL_LABELS = {1: "Below upper secondary", 2: "Upper secondary, general (ref.)",
                3: "Upper secondary, vocational", 4: "Short-cycle tertiary",
                5: "Bachelor", 6: "Master / PhD"}

# Chart colours: one colour per COUNTRY (high contrast, colour-blind checked),
# marker shape per SOURCE. Korea appears twice (KLIPS circle, PIAAC square).
COUNTRY_COLORS = {"CN": "#257de0", "KR": "#f47230", "DE": "#00b894"}
SOURCE_MARKERS = {"CFPS": "o", "KLIPS": "o", "PIAAC": "s"}
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"


# ----------------------------------------------------------------------------
# 1. Load and check the files
# ----------------------------------------------------------------------------
def load_data(folder):
    """Read every CSV in the folder and stack them into one table."""
    files = sorted(Path(folder).glob("*.csv"))
    if not files:
        raise SystemExit(f"No CSV files found in {folder}")
    frames = []
    for f in files:
        d = pd.read_csv(f)
        missing = [c for c in ALL_COLUMNS if c not in d.columns]
        if missing:
            raise SystemExit(f"{f.name}: missing columns {missing}. "
                             "Compare with data_template.csv.")
        for col in ["female", "employee", "urban", "hukou_urban"]:
            bad = ~d[col].isin([0, 1]) & d[col].notna()
            if bad.any():
                raise SystemExit(f"{f.name}: column {col} must be 0/1/empty, "
                                 f"found {sorted(d.loc[bad, col].unique().tolist())[:5]}")
        if (d["weight"].isna() | (d["weight"] <= 0)).any():
            raise SystemExit(f"{f.name}: weight must be > 0 for every row")
        print(f"  loaded {f.name}: {len(d):,} rows")
        frames.append(d[ALL_COLUMNS])
    df = pd.concat(frames, ignore_index=True)
    df["dataset"] = df["country"] + " " + df["source"]     # e.g. "CN CFPS"
    return df


# ----------------------------------------------------------------------------
# 2. Build the analysis variables (same rules for every file)
# ----------------------------------------------------------------------------
def weighted_z(x, w):
    """Standardise x to weighted mean 0, SD 1."""
    ok = x.notna()
    m = np.average(x[ok], weights=w[ok])
    sd = np.sqrt(np.average((x[ok] - m) ** 2, weights=w[ok]))
    return (x - m) / sd


def prepare(d):
    """Sample selection and variable construction for ONE dataset."""
    d = d.copy()
    n0 = len(d)

    # Hourly wage: use it directly, otherwise monthly / (weekly hours * 4.33).
    # If a survey has NO hours at all (CFPS), we fall back to monthly earnings:
    # the return is then "% more monthly earnings", which also contains any
    # difference in hours worked. This is flagged in the tables and charts.
    from_monthly = d["monthly_wage"] / (d["weekly_hours"] * WEEKS_PER_MONTH)
    d["wage"] = d["hourly_wage"].fillna(from_monthly)
    d["wage_type"] = "hourly"
    if d["wage"].isna().all() and d["monthly_wage"].notna().any():
        d["wage"] = d["monthly_wage"]
        d["wage_type"] = "monthly (no hours)"

    # Sample: 25-64, dependent employee, positive wage, schooling known
    keep = (d["age"].between(AGE_MIN, AGE_MAX) & (d["employee"] == 1)
            & (d["wage"] > 0) & d["educ_years"].notna())
    d = d[keep].copy()

    # Winsorise: values below the 1st / above the 99th percentile are set to
    # those percentiles (outliers are capped, not deleted)
    # Done within each survey year, because nominal wages grow over time.
    by_year = d.groupby("year")["wage"]
    d["wage"] = d["wage"].clip(by_year.transform(lambda w: w.quantile(TRIM_LOW)),
                               by_year.transform(lambda w: w.quantile(TRIM_HIGH)))

    d["log_wage"] = np.log(d["wage"])
    d["exper"] = (d["age"] - d["educ_years"] - 6).clip(lower=0)
    d["exper2"] = d["exper"] ** 2 / 100      # /100 only makes the coefficient readable
    d["parent_educ"] = d[["father_educ_years", "mother_educ_years"]].max(axis=1)

    # Skill = ability proxy: average of the standardised verbal and maths
    # scores (PIAAC literacy/numeracy, CFPS word/math test). Standardising
    # makes different test scales comparable. If only one exists, use it.
    # Standardised within each survey year (test versions can differ by wave).
    parts = []
    for c in ["skill_lit", "skill_num"]:
        if d[c].notna().any():
            zc = pd.Series(np.nan, index=d.index)
            for _, g in d.groupby("year"):
                if g[c].notna().any():
                    zc[g.index] = weighted_z(g[c], g["weight"])
            parts.append(zc)
    d["skill"] = pd.concat(parts, axis=1).mean(axis=1, skipna=False) if parts else np.nan

    years = sorted(d["year"].unique())
    print(f"  {d['dataset'].iloc[0]}: {n0:,} rows -> {len(d):,} in sample "
          f"(years {years}, wage = {d['wage_type'].iloc[0]})")
    return d


# ----------------------------------------------------------------------------
# 3. Regressions
# ----------------------------------------------------------------------------
def has(d, col, share=0.9):
    """True if the column has data for at least `share` of this dataset."""
    return d[col].notna().mean() > share


def multi_year(d):
    return d["year"].nunique() > 1


def controls(d, drop=()):
    """Control variables that exist in this dataset."""
    c = ["exper", "exper2", "female"]
    if has(d, "urban"):
        c.append("urban")
    if has(d, "region"):
        c.append("C(region)")                # region fixed effects
    if multi_year(d):
        c.append("C(year)")                  # year fixed effects (pooled waves)
    return [x for x in c if x not in drop]


def fit(d, rhs):
    """Weighted least squares with robust (or clustered) standard errors."""
    formula = "log_wage ~ " + " + ".join(rhs)
    needed = [v for v in ["log_wage", "weight", "educ_years", "parent_educ",
                          "skill", "urban", "region", "female"]
              if v in formula]
    d = d.dropna(subset=needed)
    model = smf.wls(formula, data=d, weights=d["weight"])
    used = d.loc[model.data.row_labels]      # rows that really enter the regression
    if used["cluster_id"].notna().all():
        res = model.fit(cov_type="cluster",
                        cov_kwds={"groups": pd.factorize(used["cluster_id"])[0]})
    elif used["person_id"].duplicated().any():
        # Panel: the same person appears in several waves -> their errors are
        # correlated, so we cluster the standard errors by person
        res = model.fit(cov_type="cluster",
                        cov_kwds={"groups": pd.factorize(used["person_id"])[0]})
    else:
        res = model.fit(cov_type="HC1")      # heteroskedasticity-robust
    return res


def tidy(res, dataset, model, group="All"):
    """Turn a regression result into rows: one row per coefficient."""
    ci = res.conf_int()
    out = pd.DataFrame({
        "dataset": dataset, "model": model, "group": group,
        "term": res.params.index, "coef": res.params.values,
        "se": res.bse.values, "p": res.pvalues.values,
        "ci_low": ci[0].values, "ci_high": ci[1].values,
        "n": int(res.nobs), "r2": res.rsquared,
    })
    return out[~out["term"].str.startswith(("C(region)", "C(year)"))]   # hide FE


def run_models(d):
    name = d["dataset"].iloc[0]
    base = ["educ_years"] + controls(d)
    rows = []

    # M1 on the full sample
    rows.append(tidy(fit(d, base), name, "M1 full sample"))

    # Common sample = everybody with the extra variables this dataset has
    extra = [v for v in ["parent_educ", "skill"] if has(d, v, share=0.3)]
    common = d.dropna(subset=extra)
    rows.append(tidy(fit(common, base), name, "M1 common sample"))
    if "parent_educ" in extra:
        rows.append(tidy(fit(common, base + ["parent_educ"]), name,
                         "M2 + parental educ."))
    if "skill" in extra:
        rows.append(tidy(fit(common, base + extra), name, "M3 + skills"))

    # M4 degree dummies (reference = 2, general upper secondary)
    deg = ["C(educ_level, Treatment(reference=2))"] + controls(d)
    rows.append(tidy(fit(d, deg), name, "M4 degrees"))

    # M5 signaling check (LE6 slides 51-52): if degrees still pay after we
    # control for tested skills, the degree itself is worth something on the
    # market (a signal), not only the skills learned. Both on the skill sample.
    if "skill" in extra:
        skill_s = d.dropna(subset=["skill"])
        rows.append(tidy(fit(skill_s, deg), name, "M4 degrees (skill sample)"))
        rows.append(tidy(fit(skill_s, deg + ["skill"]), name, "M5 degrees + skills"))

    # Panel files: M1 separately for each survey year (robustness check)
    if multi_year(d):
        for y, sub in d.groupby("year"):
            rows.append(tidy(fit(sub, ["educ_years"] + controls(sub)), name,
                             "M1 by year", str(y)))

    # Splits of M1: by sex for everybody; for China also urban/rural and hukou
    for g, lab in [(0, "Men"), (1, "Women")]:
        sub = d[d["female"] == g]
        rows.append(tidy(fit(sub, ["educ_years"] + controls(d, drop=["female"])),
                         name, "M1 split", lab))
    if d["country"].iloc[0] == "CN":
        for col, labs in [("urban", ("Rural", "Urban")),
                          ("hukou_urban", ("Agricultural hukou", "Non-agric. hukou"))]:
            if has(d, col):
                for g in (0, 1):
                    sub = d[d[col] == g]
                    rows.append(tidy(fit(sub, ["educ_years"] + controls(d, drop=[col])),
                                     name, "M1 split", labs[g]))
        # Cohorts (LE6 slide 40): China expanded university places from 1999.
        # People born 1981 or later were 18 in 1999 or later -> "expansion cohort".
        born = d["year"] - d["age"]
        for lab, sub in [("Born before 1981", d[born < 1981]),
                         ("Born 1981 or later", d[born >= 1981])]:
            rows.append(tidy(fit(sub, ["educ_years"] + controls(d)), name, "M1 split", lab))
    return pd.concat(rows, ignore_index=True)


# ----------------------------------------------------------------------------
# 4. Tables
# ----------------------------------------------------------------------------
def stars(p):
    return "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.1 else ""


def cell(r, pct=True):
    """'7.12 (0.21)***' - coefficient x100 = approx. % wage gain."""
    if pct:
        return f"{r.coef*100:.2f} ({r.se*100:.2f}){stars(r.p)}"
    return f"{r.coef:.3f} ({r.se:.3f}){stars(r.p)}"


def make_tables(res):
    t = {}
    # Returns to one more year of schooling, by model
    edu = res[(res["term"] == "educ_years") & (res["group"] == "All")]
    order = ["M1 full sample", "M1 common sample", "M2 + parental educ.", "M3 + skills"]
    t["returns"] = edu.pivot(index="dataset", columns="model", values="txt") \
        .reindex(columns=order).fillna("-")
    t["returns"]["N (common)"] = edu[edu["model"] == "M1 common sample"] \
        .set_index("dataset")["n"]

    # Sheepskin: degree dummies, in % (exp(b)-1 is the exact % gap)
    m4 = res[(res["model"] == "M4 degrees") & res["term"].str.startswith("C(educ_level")].copy()
    m4["level"] = m4["term"].str.extract(r"\[T\.(\d+)")[0].astype(float).astype(int)
    m4["label"] = m4["level"].map(LEVEL_LABELS)
    m4["txt"] = [f"{(np.exp(b)-1)*100:+.1f}%{stars(p)}" for b, p in zip(m4.coef, m4.p)]
    t["sheepskin"] = m4.pivot(index="label", columns="dataset", values="txt") \
        .reindex([LEVEL_LABELS[k] for k in (1, 3, 4, 5, 6)]).fillna("-")

    # Splits
    sp = res[(res["model"] == "M1 split") & (res["term"] == "educ_years")]
    groups = ["Men", "Women", "Rural", "Urban", "Agricultural hukou", "Non-agric. hukou",
              "Born before 1981", "Born 1981 or later"]
    t["splits"] = sp.pivot(index="group", columns="dataset", values="txt") \
        .reindex([g for g in groups if g in set(sp["group"])]).fillna("-")

    # Ability bias (LE6 slide 36: test scores cut the OLS return by 10-25%)
    b = edu.pivot(index="dataset", columns="model", values="coef")
    ab = pd.DataFrame(index=b.index)
    ab["M1 common (%)"] = (b["M1 common sample"] * 100).round(2)
    if "M2 + parental educ." in b:
        ab["M2 (%)"] = (b["M2 + parental educ."] * 100).round(2)
        ab["drop M1->M2"] = ((1 - b["M2 + parental educ."] / b["M1 common sample"]) * 100) \
            .round(0).map(lambda x: "-" if pd.isna(x) else f"-{x:.0f}%")
    if "M3 + skills" in b:
        ab["M3 (%)"] = (b["M3 + skills"] * 100).round(2)
        ab["drop M1->M3"] = ((1 - b["M3 + skills"] / b["M1 common sample"]) * 100) \
            .round(0).map(lambda x: "-" if pd.isna(x) else f"-{x:.0f}%")
    ab["lecture benchmark"] = "-10% to -25%"
    t["ability bias"] = ab.fillna("-")

    # Signaling (LE6 slides 51-52): degree premiums without vs with skills
    sg = res[res["model"].isin(["M4 degrees (skill sample)", "M5 degrees + skills"])
             & res["term"].str.startswith("C(educ_level")].copy()
    if len(sg):
        sg["level"] = sg["term"].str.extract(r"\[T\.(\d+)")[0].astype(int).map(LEVEL_LABELS)
        sg["txt"] = [f"{(np.exp(b_)-1)*100:+.1f}%{stars(p_)}" for b_, p_ in zip(sg.coef, sg.p)]
        sg["col"] = sg["dataset"] + " | " + sg["model"].map(
            {"M4 degrees (skill sample)": "without skills", "M5 degrees + skills": "with skills"})
        t["signaling"] = sg.pivot(index="level", columns="col", values="txt") \
            .reindex([LEVEL_LABELS[k] for k in (1, 3, 4, 5, 6)]).dropna(how="all").fillna("-")
        order = [f"{ds} | {w}" for ds in sorted(sg["dataset"].unique())
                 for w in ("without skills", "with skills")]
        t["signaling"] = t["signaling"].reindex(columns=[c for c in order
                                                         if c in t["signaling"].columns])

    # Panel files: return to schooling in each survey year
    by = res[(res["model"] == "M1 by year") & (res["term"] == "educ_years")]
    if len(by):
        t["by year"] = by.pivot(index="group", columns="dataset", values="txt").fillna("-")

    # Full regression output per dataset (for the appendix)
    for ds, g in res[res["group"] == "All"].groupby("dataset"):
        g = g.assign(term=g["term"].replace(
            {f"C(educ_level, Treatment(reference=2))[T.{k}{suffix}]": f"Degree: {v}"
             for k, v in LEVEL_LABELS.items() for suffix in ("", ".0")}))
        cols = [m for m in ["M1 full sample", "M1 common sample", "M2 + parental educ.",
                            "M3 + skills", "M4 degrees", "M4 degrees (skill sample)",
                            "M5 degrees + skills"] if m in set(g["model"])]
        full = g.pivot_table(index="term", columns="model", values="txt_raw",
                             aggfunc="first", sort=False).reindex(columns=cols).fillna("")
        stats = g.groupby("model").agg(N=("n", "first"), R2=("r2", "first"))
        stats["N"] = stats["N"].map("{:,}".format)
        stats["R2"] = stats["R2"].map("{:.3f}".format)
        stats = stats.T.reindex(columns=cols)
        t[f"full {ds}"] = pd.concat([full, stats])
    return t


def oecd_benchmark():
    """Tertiary earnings premium from the OECD file (all 4 countries incl. AU)."""
    f = HERE.parent / "returns-to-education" / "oecd_relative_earnings_2024.csv"
    if not f.exists():
        return None
    o = pd.read_csv(f)
    o = o[(o["sex"] == "_T") & (o["age"] == "Y25T64") & (o["work_time"] == "FT")
          & (o["year"] == 2024)]
    o = o.pivot(index="country", columns="isced_level",
                values="relative_earnings_upper_secondary_100")
    keep = [c for c in ["0T2", "35_45", "5", "6", "7_8", "5T8"] if c in o.columns]
    return (o[keep] - 100).round(1)      # % premium vs. upper secondary


# ----------------------------------------------------------------------------
# 5. Charts
# ----------------------------------------------------------------------------
def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#c2c2c2")
    ax.tick_params(colors=INK2)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def dot_chart(data, xcats, xcol, title, ylabel, path, note):
    """Dots with 95% CI; x = categories, one series per dataset."""
    datasets = sorted(data["dataset"].unique())
    fig, ax = plt.subplots(figsize=(10, 5.2))
    width = 0.7 / max(len(datasets), 1)
    # Offsets are computed per category, so a category with only one dataset
    # (e.g. hukou, China only) sits centred under its label
    present = {c: [d for d in datasets if ((data["dataset"] == d) & (data[xcol] == c)).any()]
               for c in xcats}
    for ds in datasets:
        country, source = ds.split()
        g = data[data["dataset"] == ds].set_index(xcol).reindex(xcats)
        x = np.array([k + (present[c].index(ds) - (len(present[c]) - 1) / 2) * width
                      if ds in present[c] else np.nan for k, c in enumerate(xcats)])
        ax.errorbar(x, g["coef"] * 100,
                    yerr=[(g["coef"] - g["ci_low"]) * 100, (g["ci_high"] - g["coef"]) * 100],
                    fmt=SOURCE_MARKERS.get(source, "o"), color=COUNTRY_COLORS.get(country, INK),
                    markersize=9, elinewidth=2, capsize=0, markeredgecolor="white",
                    markeredgewidth=1.5, label=ds, linestyle="none")
    ax.set_xticks(range(len(xcats)), xcats, color=INK)
    ax.set_ylabel(ylabel, color=INK2)
    ax.set_title(title, loc="left", color=INK, fontsize=13, fontweight="bold")
    ax.axhline(0, color="#c2c2c2", linewidth=1)
    style(ax)
    ax.legend(frameon=False, ncol=len(datasets), loc="upper left",
              bbox_to_anchor=(0, -0.1), labelcolor=INK)
    fig.text(0.01, 0.01, note, color=INK2, fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def make_charts(res, out, note):
    edu = res[(res["term"] == "educ_years") & (res["group"] == "All")]
    order = ["M1 full sample", "M1 common sample", "M2 + parental educ.", "M3 + skills"]
    dot_chart(edu, order, "model", "Return to one more year of schooling",
              "% higher wage per year of schooling (95% CI)", out / "fig_returns_by_model.png", note)

    m4 = res[(res["model"] == "M4 degrees") & res["term"].str.startswith("C(educ_level")].copy()
    m4["level"] = m4["term"].str.extract(r"\[T\.(\d+)")[0].astype(int).map(LEVEL_LABELS)
    for c in ["coef", "ci_low", "ci_high"]:             # log points -> exact %
        m4[c] = np.exp(m4[c]) - 1
    dot_chart(m4, [LEVEL_LABELS[k] for k in (1, 3, 4, 5, 6)], "level",
              "Wage gap by highest degree vs. general upper secondary",
              "% wage difference (95% CI)", out / "fig_sheepskin.png", note)

    by = res[(res["model"] == "M1 by year") & (res["term"] == "educ_years")]
    if len(by):
        dot_chart(by, sorted(by["group"].unique()), "group",
                  "Return to schooling by survey year (Model 1)",
                  "% higher wage per year of schooling (95% CI)",
                  out / "fig_by_year.png", note)

    sp = res[(res["model"] == "M1 split") & (res["term"] == "educ_years")]
    groups = [g for g in ["Men", "Women", "Rural", "Urban", "Agricultural hukou",
                          "Non-agric. hukou", "Born before 1981", "Born 1981 or later"]
              if g in set(sp["group"])]
    dot_chart(sp, groups, "group", "Return to schooling by group (Model 1)",
              "% higher wage per year of schooling (95% CI)", out / "fig_splits.png", note)


def mincer_scatter(prepared, out, note, min_n=30):
    """Classic Mincer picture: log hourly wage against years of schooling.

    Thousands of dots would be unreadable, so we use a BINNED SCATTER: one dot
    per (rounded) year of schooling = weighted mean log wage of everybody with
    that schooling; dot size = number of people. The line is a simple weighted
    regression of log wage on schooling (no controls), its slope is in the legend.
    Countries use different currencies, so each dataset's log wage is shown
    relative to its own mean (only the slope matters, not the level).
    """
    fig, ax = plt.subplots(figsize=(10, 5.6))
    for d in sorted(prepared, key=lambda x: x["dataset"].iloc[0]):
        ds = d["dataset"].iloc[0]
        country, source = ds.split()
        color = COUNTRY_COLORS.get(country, INK)
        # Relative to the mean of each survey year (removes currency and
        # nominal wage growth, so pooled panel waves can share one picture)
        y = d["log_wage"] - d.groupby("year")["log_wage"].transform(
            lambda s: np.average(s, weights=d.loc[s.index, "weight"]))

        # Dots: weighted mean per year of schooling (bins with < min_n people dropped)
        b = pd.DataFrame({"x": d["educ_years"].round(), "y": y, "w": d["weight"]})
        bins = b.groupby("x").apply(lambda g: pd.Series({
            "y": np.average(g["y"], weights=g["w"]), "n": len(g)}), include_groups=False)
        bins = bins[bins["n"] >= min_n]
        ax.scatter(bins.index, bins["y"], s=20 + bins["n"] / bins["n"].max() * 180,
                   color=color, marker=SOURCE_MARKERS.get(source, "o"), alpha=0.85,
                   edgecolors="white", linewidths=1.5, zorder=3)

        # Line: bivariate weighted OLS on the individual data
        slope, intercept = np.polyfit(d["educ_years"], y, 1, w=np.sqrt(d["weight"]))
        # Draw the line only where most of the data is (1st-99th percentile of
        # schooling), so it does not run into empty areas
        lo, hi = d["educ_years"].quantile([0.01, 0.99])
        xs = np.linspace(lo, hi, 50)
        ax.plot(xs, intercept + slope * xs, color=color, linewidth=2,
                linestyle="--" if source == "PIAAC" else "-",
                label=f"{ds}: {slope*100:.1f}% per year", zorder=2)

    ax.set_xlabel("Years of schooling", color=INK2)
    ax.set_ylabel("Log wage (relative to country-year mean)", color=INK2)
    ax.set_title("Log wages rise with schooling: the Mincer relationship",
                 loc="left", color=INK, fontsize=13, fontweight="bold")
    style(ax)
    ax.legend(frameon=False, loc="upper left", labelcolor=INK)
    fig.text(0.01, 0.01, note + "\nDots: mean per year of schooling, size = N. "
             "Lines: no controls.", color=INK2, fontsize=8)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out / "fig_mincer_scatter.png", dpi=200)
    plt.close(fig)


def oecd_chart(o, out):
    """Bar chart of the OECD tertiary premium, one colour, labelled bars."""
    s = o["5T8"].sort_values()
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.barh(s.index, s.values, color="#257de0", height=0.6)
    for y, v in enumerate(s.values):
        ax.text(v + 1, y, f"+{v:.0f}%", va="center", color=INK)
    ax.set_title("Tertiary earnings premium vs. upper secondary (OECD, 2024)",
                 loc="left", color=INK, fontsize=12, fontweight="bold")
    ax.set_xlabel("% higher earnings, full-time workers aged 25-64", color=INK2)
    style(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID)
    fig.text(0.01, 0.01, "Source: OECD Education at a Glance. China not covered.",
             color=INK2, fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out / "fig_oecd_benchmark.png", dpi=200)
    plt.close(fig)


# ----------------------------------------------------------------------------
# 6. Main
# ----------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=str(HERE / "data_simulated"))
    args = p.parse_args()
    data_dir = Path(args.data)
    out = HERE / f"output_{data_dir.name}"
    out.mkdir(exist_ok=True)
    simulated = "simulated" in data_dir.name
    note = ("SIMULATED DATA - test run, not real results" if simulated
            else "Weighted OLS, robust/clustered SEs. Sample: employees aged 25-64.")

    print("1) Loading data")
    df = load_data(data_dir)
    print("2) Preparing variables")
    prepared = [prepare(g) for _, g in df.groupby("dataset")]
    monthly = [d["dataset"].iloc[0] for d in prepared
               if d["wage_type"].iloc[0] != "hourly"]
    if monthly:
        note += f"  |  {', '.join(monthly)}: log MONTHLY earnings (no hours in data)"
    print("3) Running regressions")
    res = pd.concat([run_models(d) for d in prepared], ignore_index=True)
    res["txt"] = [cell(r) for r in res.itertuples()]
    res["txt_raw"] = [cell(r, pct=False) for r in res.itertuples()]
    res.to_csv(out / "results_all_coefficients.csv", index=False)

    print("4) Tables and charts")
    tables = make_tables(res)
    o = oecd_benchmark()
    if o is not None:
        tables["oecd benchmark"] = o
        oecd_chart(o, out)
    with pd.ExcelWriter(out / "tables.xlsx") as xl:
        for name, t in tables.items():
            t.to_excel(xl, sheet_name=name[:31])
    with open(out / "tables.md", "w") as f:
        if simulated:
            f.write("> **SIMULATED DATA - test run, not real results.**\n\n")
        if monthly:
            f.write(f"> {', '.join(monthly)}: dependent variable is log **monthly** "
                    "earnings (no working hours in the data).\n\n")
        f.write("Cells: coefficient x100 (SE x100); approx. % wage change. "
                "*** p<0.01, ** p<0.05, * p<0.1\n\n")
        for name, t in tables.items():
            f.write(f"## {name}\n\n{t.to_markdown()}\n\n")
    make_charts(res, out, note)
    mincer_scatter(prepared, out, note)

    print("\nReturn to one year of schooling (% per year):")
    print(tables["returns"].to_string())
    print(f"\nDone. Results in {out}")


if __name__ == "__main__":
    main()
