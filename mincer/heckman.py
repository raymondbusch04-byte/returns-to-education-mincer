"""
heckman.py - corrects the return to schooling for SELECTION INTO EMPLOYMENT
(Heckman two-step, Lecture LE2 slides 45/47). Korea, KLIPS.

Problem: we only see a wage for people who work. If the women who work are
not a random part of all women (e.g. those with the best pay offers work,
the others stay at home), OLS on workers is biased.

Two steps:
  1. PROBIT: who works?  P(work) = Phi(educ, exper, exper^2, region, year,
     married, kids aged 0-6)
     -> from it the Inverse Mills Ratio (IMR) = phi(xb) / Phi(xb) per worker:
        "how surprising is it that this person works?"
  2. WAGE REGRESSION on workers, as in Model 1, plus the IMR as an extra
     variable. Its coefficient (lambda) shows the direction of selection:
     lambda > 0 -> workers earn more than non-workers with the same
     characteristics would (positive selection).

Exclusion restriction: married and small kids affect WHETHER someone works,
but (we assume) not the wage offer itself. They are in step 1 only. Without
such variables the model is identified only by the non-linearity of the probit.

Standard errors: the IMR is itself estimated, so the usual SEs are too small.
We bootstrap: re-draw persons (all their years together) B times and repeat
both steps.

Run:   python3 heckman.py                 # reads data_real/KR_KLIPS.csv
       python3 heckman.py --boot 200      # more bootstrap draws
Output: output_heckman/heckman.md, heckman.csv, fig_heckman.png
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import norm

HERE = Path(__file__).parent
WEEKS_PER_MONTH = 4.33
COLORS = {"OLS (workers only)": "#f47230", "Heckman corrected": "#6a4ce2"}
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"


def prepare(path):
    d = pd.read_csv(path)
    d = d[d["age"].between(25, 64) & d["educ_years"].notna()
          & d["married"].notna() & d["kids_u6"].notna() & d["female"].notna()]
    # Self-employed have no wage in the same sense -> left out of both steps
    d = d[d["work_status"] != 2].copy()
    d["wage"] = d["monthly_wage"] / (d["weekly_hours"] * WEEKS_PER_MONTH)
    d["works"] = ((d["work_status"] == 1) & (d["wage"] > 0)).astype(int)
    # Wage workers without usable wage: drop (we cannot tell what they earn)
    d = d[~((d["work_status"] == 1) & (d["works"] == 0))].copy()
    w = d["works"] == 1
    by_year = d[w].groupby("year")["wage"]
    lo = by_year.transform(lambda s: s.quantile(0.01))
    hi = by_year.transform(lambda s: s.quantile(0.99))
    d.loc[w, "wage"] = d.loc[w, "wage"].clip(lo, hi)
    d["log_wage"] = np.log(d["wage"])
    d["exper"] = (d["age"] - d["educ_years"] - 6).clip(lower=0)
    d["exper2"] = d["exper"] ** 2 / 100
    d["kids"] = (d["kids_u6"] > 0).astype(int)
    d["region"] = d["region"].astype(str)
    return d


SEL = "works ~ educ_years + exper + exper2 + married + kids + C(region) + C(year)"
OUT = "log_wage ~ educ_years + exper + exper2 + C(region) + C(year)"


def two_step(d):
    """Returns (probit result, OLS result, Heckman result)."""
    probit = smf.probit(SEL, data=d).fit(disp=False)
    xb = probit.fittedvalues                      # linear index x'b
    d = d.assign(imr=norm.pdf(xb) / norm.cdf(xb))
    workers = d[d["works"] == 1]
    ols = smf.wls(OUT, data=workers, weights=workers["weight"]).fit()
    heck = smf.wls(OUT + " + imr", data=workers, weights=workers["weight"]).fit()
    return probit, ols, heck


def bootstrap(d, B, seed=1):
    """Cluster bootstrap by person: draw persons with replacement."""
    rng = np.random.default_rng(seed)
    ids = d["person_id"].unique()
    groups = {k: g for k, g in d.groupby("person_id")}
    draws = []
    for b in range(B):
        pick = rng.choice(ids, size=len(ids), replace=True)
        s = pd.concat([groups[i] for i in pick], ignore_index=True)
        try:
            _, ols, heck = two_step(s)
            draws.append((ols.params["educ_years"], heck.params["educ_years"],
                          heck.params["imr"]))
        except Exception:                          # rare: probit does not converge
            continue
    return np.array(draws)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(HERE / "data_real" / "KR_KLIPS.csv"))
    ap.add_argument("--boot", type=int, default=100)
    a = ap.parse_args()
    out = HERE / "output_heckman"
    out.mkdir(exist_ok=True)

    d = prepare(a.data)
    rows, first = [], []
    for g, lab in [(1, "Women"), (0, "Men")]:
        s = d[d["female"] == g]
        print(f"{lab}: {len(s):,} person-years, {s['works'].mean():.0%} work for a wage")
        probit, ols, heck = two_step(s)
        bs = bootstrap(s, a.boot)
        print(f"   bootstrap: {len(bs)} of {a.boot} draws ok")
        se = bs.std(axis=0, ddof=1)
        for name, coef, sd in [("OLS (workers only)", ols.params["educ_years"], se[0]),
                               ("Heckman corrected", heck.params["educ_years"], se[1])]:
            rows.append({"group": lab, "method": name, "coef": coef, "se": sd,
                         "n_workers": int(ols.nobs), "n_all": len(s)})
        rows.append({"group": lab, "method": "lambda (IMR coefficient)",
                     "coef": heck.params["imr"], "se": se[2],
                     "n_workers": int(ols.nobs), "n_all": len(s)})
        # Step 1: average marginal effects of the exclusion variables
        me = probit.get_margeff().summary_frame()
        for v, txt in [("married", "Married"), ("kids", "Child aged 0-6 in household"),
                       ("educ_years", "Years of schooling")]:
            first.append({"group": lab, "variable": txt,
                          "effect on P(work), pp": round(me.loc[v, "dy/dx"] * 100, 1),
                          "se": round(me.loc[v, "Std. Err."] * 100, 1)})

    r = pd.DataFrame(rows)
    r["z"] = r["coef"] / r["se"]
    r.to_csv(out / "heckman.csv", index=False)

    fmt = lambda row: (f"{row.coef*100:.2f} ({row.se*100:.2f})" if "lambda" not in row.method
                       else f"{row.coef:.3f} ({row.se:.3f})")
    r["txt"] = [fmt(x) for x in r.itertuples()]
    tab = r.pivot(index="method", columns="group", values="txt")[["Women", "Men"]]
    fs = pd.DataFrame(first).assign(
        txt=lambda x: x["effect on P(work), pp"].map("{:+.1f}".format) + " (" +
        x["se"].map("{:.1f}".format) + ")").pivot(index="variable", columns="group",
                                                  values="txt")[["Women", "Men"]]
    with open(out / "heckman.md", "w") as f:
        f.write("# Heckman selection correction, Korea (KLIPS 2018-2024)\n\n")
        f.write("Return to one year of schooling, x100 (bootstrap SE, "
                f"{a.boot} draws by person). lambda > 0 = positive selection.\n\n")
        f.write(tab.to_markdown() + "\n\n")
        f.write("## Step 1 (probit): who works for a wage?\n\n"
                "Average marginal effect in percentage points (SE).\n\n")
        f.write(fs.to_markdown() + "\n\n")
        f.write("N: " + ", ".join(f"{g}: {int(n):,} person-years, {int(w):,} with wage"
                for g, n, w in r.groupby("group")[["n_all", "n_workers"]].first()
                .reset_index().values) + "\n")
    print("\n" + tab.to_string() + "\n\n" + fs.to_string())

    # Chart: OLS vs Heckman by sex
    fig, ax = plt.subplots(figsize=(8, 4.8))
    cc = r[r["method"] != "lambda (IMR coefficient)"]
    for i, (m, color) in enumerate(COLORS.items()):
        g = cc[cc["method"] == m].set_index("group").reindex(["Women", "Men"])
        x = np.arange(2) + (i - 0.5) * 0.25
        ax.errorbar(x, g["coef"] * 100, yerr=1.96 * g["se"] * 100, fmt="o", color=color,
                    markersize=10, elinewidth=2, capsize=0, markeredgecolor="white",
                    markeredgewidth=1.5, label=m, linestyle="none")
        for xi, v in zip(x, g["coef"] * 100):
            ax.text(xi + 0.05, v, f"{v:.1f}%", va="center", color=INK, fontsize=9)
    ax.set_xticks([0, 1], ["Women", "Men"], color=INK)
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylabel("% higher hourly wage per year of schooling (95% CI)", color=INK2)
    ax.set_title("Korea: return to schooling with and without selection correction",
                 loc="left", color=INK, fontsize=12, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#c2c2c2")
    ax.tick_params(colors=INK2)
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, -0.08), ncol=2,
              labelcolor=INK)
    fig.text(0.01, 0.01, "KLIPS 2018-2024, wage workers vs. not working, aged 25-64. "
             "Exclusion: married, child 0-6. Bootstrap CI.", color=INK2, fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out / "fig_heckman.png", dpi=200)
    plt.close(fig)
    print(f"\nDone. Results in {out}")


if __name__ == "__main__":
    main()
