"""Statistical analysis of the Uccle annual temperature series (1833-2025).

Research question
    Is Brussels (Uccle) warming faster than it used to? Is the long-term trend
    linear, or has the warming accelerated - and if so, when?

Analysis 1  Trend shape: linear vs quadratic vs cubic regression
            (nested F-tests, AIC/BIC, blocked cross-validation, HAC standard errors,
            warming rates in different periods).
Analysis 2  Change-point: continuous piecewise-linear ("hockey-stick") regression with
            an unknown break year; significance by parametric bootstrap under a
            linear + AR(1) null; bootstrap confidence intervals.
Robustness  Same key quantities under alternative data-construction choices.

Inputs : data/processed/uccle_annual.csv
Outputs: results/results.json, results/fits.csv, results/bootstrap_changepoint.csv,
         results/robustness.csv
Run    : python src/analysis.py
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
RES = ROOT / "results"

SEED = 42            # fixed seed -> bootstrap results are reproducible
B = 2000             # bootstrap replicates
TRIM = 0.15          # break year must leave >= 15 % of the years on each side
CENTER = 1929        # time is centred on 1929 (approx. mean year) for numerical stability
BASE = (1961, 1990)


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def poly_design(year, degree):
    """Columns 1, u, u^2, ... with u = (year - 1929)/100 (time in centuries)."""
    u = (np.asarray(year, float) - CENTER) / 100.0
    return np.column_stack([u ** k for k in range(degree + 1)])


def hac_lags(n):
    return int(np.floor(4 * (n / 100) ** (2 / 9)))      # Newey-West rule of thumb


def aic_bic(sse, n, p_eff):
    """Gaussian AIC/BIC; p_eff = number of fitted parameters (mean parameters + break year)
    plus one for the error variance."""
    k = p_eff + 1
    base = n * np.log(sse / n)
    return base + 2 * k, base + np.log(n) * k


def ar1_phi(resid_by_year: pd.Series) -> float:
    """Lag-1 autocorrelation of residuals, using only pairs of consecutive calendar years."""
    yrs = resid_by_year.index.values
    v = resid_by_year.values
    k = np.where(np.diff(yrs) == 1)[0]
    return float(np.sum(v[k] * v[k + 1]) / np.sum(v ** 2))


def simulate_ar1(rng, phi, sigma_eps, n_steps, n_rep):
    e = np.empty((n_rep, n_steps))
    e[:, 0] = rng.normal(0, sigma_eps / np.sqrt(1 - phi ** 2), n_rep)
    for t in range(1, n_steps):
        e[:, t] = phi * e[:, t - 1] + rng.normal(0, sigma_eps, n_rep)
    return e


# --- piecewise-linear model ---------------------------------------------------
def pw_design(t, tau):
    """y = a + b1 (t - tau) + delta * max(t - tau, 0);  slope before = b1, after = b1 + delta."""
    return np.column_stack([np.ones_like(t), t - tau, np.maximum(t - tau, 0.0)])


class PiecewiseGrid:
    """Pre-computes orthonormal bases for every candidate break year so that the
    SSE of all candidate models can be evaluated for thousands of bootstrap series at once."""

    def __init__(self, years, taus):
        self.years = np.asarray(years, float)
        self.taus = np.asarray(taus, float)
        self.Q = []
        for tau in self.taus:
            q, _ = np.linalg.qr(pw_design(self.years, tau))
            self.Q.append(q)

    def sse_all(self, Y):
        """Y: (B, n) array -> SSE matrix (B, n_taus)."""
        tot = (Y ** 2).sum(axis=1)
        out = np.empty((Y.shape[0], len(self.taus)))
        for j, q in enumerate(self.Q):
            out[:, j] = tot - ((Y @ q) ** 2).sum(axis=1)
        return out

    def fit(self, y):
        """Best break for one series -> dict(tau, a, b1, delta, sse)."""
        sse = self.sse_all(y[None, :])[0]
        j = int(np.argmin(sse))
        coef, *_ = np.linalg.lstsq(pw_design(self.years, self.taus[j]), y, rcond=None)
        return dict(j=j, tau=float(self.taus[j]), a=coef[0], b1=coef[1], delta=coef[2], sse=float(sse[j]))


def pw_predict(years, tau, a, b1, delta):
    t = np.asarray(years, float)
    return a + b1 * (t - tau) + delta * np.maximum(t - tau, 0.0)


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------
def run_variant(ann: pd.DataFrame, col: str, start: int = 1833):
    """Light-weight summary (no bootstrap) for the robustness table."""
    d = ann[(ann.year >= start) & ann[col].notna()]
    y = d[col].values
    yrs = d.year.values.astype(float)
    n = len(y)
    X1 = poly_design(yrs, 1)
    X2 = poly_design(yrs, 2)
    m1 = sm.OLS(y, X1).fit(cov_type="HAC", cov_kwds={"maxlags": hac_lags(n)})
    m2 = sm.OLS(y, X2).fit(cov_type="HAC", cov_kwds={"maxlags": hac_lags(n)})
    lo = int(np.ceil(yrs.min() + TRIM * (yrs.max() - yrs.min())))
    hi = int(np.floor(yrs.max() - TRIM * (yrs.max() - yrs.min())))
    grid = PiecewiseGrid(yrs, np.arange(lo, hi + 1))
    f = grid.fit(y)
    sse1 = float(np.sum(m1.resid ** 2))
    F = (sse1 - f["sse"]) / (f["sse"] / (n - 3))
    ts = stats.theilslopes(y, yrs)
    return dict(
        n_years=n, first_year=int(yrs.min()), last_year=int(yrs.max()),
        linear_slope_C_per_decade=m1.params[1] * 0.1,
        quad_coef_p_value_HAC=float(m2.pvalues[2]),
        theil_sen_slope_C_per_decade=ts[0] * 10,
        break_year=f["tau"],
        slope_before_C_per_decade=f["b1"] * 10,
        slope_after_C_per_decade=(f["b1"] + f["delta"]) * 10,
        sup_F=F,
    )


def blocked_cv(years, y, n_folds=10):
    """Contiguous-block cross-validation RMSE for several models (predict a whole decade-sized
    block that was not used for fitting)."""
    n = len(y)
    folds = np.array_split(np.arange(n), n_folds)
    res = {"linear": [], "quadratic": [], "cubic": [], "piecewise": []}
    for te in folds:
        tr = np.setdiff1d(np.arange(n), te)
        for name, deg in [("linear", 1), ("quadratic", 2), ("cubic", 3)]:
            beta, *_ = np.linalg.lstsq(poly_design(years[tr], deg), y[tr], rcond=None)
            res[name].append(y[te] - poly_design(years[te], deg) @ beta)
        lo = int(np.ceil(years[tr].min() + TRIM * (years[tr].max() - years[tr].min())))
        hi = int(np.floor(years[tr].max() - TRIM * (years[tr].max() - years[tr].min())))
        g = PiecewiseGrid(years[tr], np.arange(lo, hi + 1))
        f = g.fit(y[tr])
        res["piecewise"].append(y[te] - pw_predict(years[te], f["tau"], f["a"], f["b1"], f["delta"]))
    return {k: float(np.sqrt(np.mean(np.concatenate(v) ** 2))) for k, v in res.items()}


def main():
    RES.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)
    out: dict = {"settings": dict(seed=SEED, bootstrap_replicates=B, trim=TRIM, center_year=CENTER)}

    ann_all = pd.read_csv(PROC / "uccle_annual.csv")
    ann = ann_all[ann_all.anomaly.notna()].reset_index(drop=True)
    years = ann.year.values.astype(float)
    y = ann.anomaly.values
    n = len(y)
    all_years = np.arange(int(years.min()), int(years.max()) + 1)     # incl. the 2 missing years
    out["data"] = dict(
        n_years=int(n), first_year=int(years.min()), last_year=int(years.max()),
        missing_years=[int(v) for v in all_years if v not in set(years.astype(int))],
        reference_period=f"{BASE[0]}-{BASE[1]}", sd_anomaly=float(y.std(ddof=1)),
    )

    # -------------------------------------------------- descriptive statistics
    def period_mean(a, b):
        s = ann[(ann.year >= a) & (ann.year <= b)].anomaly
        return float(s.mean()), int(s.count())

    desc = {}
    for lbl, (a, b) in {"1833_1900": (1833, 1900), "1901_1960": (1901, 1960), "1961_1990": (1961, 1990),
                        "1991_2025": (1991, 2025), "1996_2025": (1996, 2025)}.items():
        m, c = period_mean(a, b)
        desc[lbl] = dict(mean_anomaly=m, n=c)
    out["descriptive"] = desc
    out["descriptive"]["diff_1996_2025_minus_1833_1900"] = desc["1996_2025"]["mean_anomaly"] - desc["1833_1900"]["mean_anomaly"]
    out["descriptive"]["warmest_10_years"] = [int(v) for v in ann.nlargest(10, "anomaly").year]
    out["descriptive"]["coldest_5_years"] = [int(v) for v in ann.nsmallest(5, "anomaly").year]

    # ===================================================================
    # ANALYSIS 1 - trend shape: polynomial regression and model selection
    # ===================================================================
    lags = hac_lags(n)
    fits, models = {}, {}
    for name, deg in [("linear", 1), ("quadratic", 2), ("cubic", 3)]:
        X = poly_design(years, deg)
        ols = sm.OLS(y, X).fit()
        hac = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
        sse = float(np.sum(ols.resid ** 2))
        aic, bic = aic_bic(sse, n, deg + 1)
        models[name] = dict(
            params=[float(v) for v in ols.params], se_hac=[float(v) for v in hac.bse],
            p_hac=[float(v) for v in hac.pvalues],
            sse=sse, rmse=float(np.sqrt(sse / n)), r2=float(ols.rsquared), adj_r2=float(ols.rsquared_adj),
            aic=float(aic), bic=float(bic), n_params=deg + 1,
            durbin_watson=float(sm.stats.durbin_watson(ols.resid)),
            resid_lag1_autocorr=ar1_phi(pd.Series(ols.resid, index=years.astype(int))),
            shapiro_p=float(stats.shapiro(ols.resid).pvalue),
        )
        fits[name] = (X, ols, hac)

    # nested F-tests (classical, assume independent errors -> optimistic) + HAC Wald tests
    def f_test(small, big, df_extra):
        s0, s1 = models[small]["sse"], models[big]["sse"]
        k1 = models[big]["n_params"]
        F = ((s0 - s1) / df_extra) / (s1 / (n - k1))
        return dict(F=float(F), df1=df_extra, df2=int(n - k1), p_classical=float(stats.f.sf(F, df_extra, n - k1)))

    out["analysis1"] = dict(
        hac_maxlags=lags, models=models,
        f_linear_vs_quadratic=f_test("linear", "quadratic", 1),
        f_quadratic_vs_cubic=f_test("quadratic", "cubic", 1),
    )

    # blocked cross-validation (computed together with piecewise below)
    cv = blocked_cv(years, y)
    out["analysis1"]["blocked_cv_rmse"] = cv

    # warming rate (deg C / decade) of the quadratic model with HAC confidence intervals
    Xq, olsq, hacq = fits["quadratic"]
    cov = hacq.cov_params()
    rates = {}
    for yr in [1850, 1900, 1950, 1975, 2000, 2025]:
        u = (yr - CENTER) / 100.0
        g = np.array([0.0, 1.0, 2.0 * u]) / 100.0 * 10.0        # d y / d year  ->  per decade
        r = float(g @ olsq.params)
        se = float(np.sqrt(g @ cov @ g))
        rates[str(yr)] = dict(rate=r, lo=r - 1.96 * se, hi=r + 1.96 * se)
    out["analysis1"]["quadratic_rate_C_per_decade"] = rates

    # trend over fixed windows: OLS slope with HAC CI, and Theil-Sen (robust)
    windows = {}
    for a, b in [(1833, 2025), (1900, 2025), (1950, 2025), (1975, 2025), (1833, 1900), (1900, 1975)]:
        d = ann[(ann.year >= a) & (ann.year <= b)]
        yy, xx = d.anomaly.values, d.year.values.astype(float)
        X = sm.add_constant(xx - xx.mean())
        m = sm.OLS(yy, X).fit(cov_type="HAC", cov_kwds={"maxlags": hac_lags(len(yy))})
        ts = stats.theilslopes(yy, xx)
        ci = m.conf_int()[1]
        windows[f"{a}-{b}"] = dict(
            n=int(len(yy)), slope=float(m.params[1] * 10), lo=float(ci[0] * 10), hi=float(ci[1] * 10),
            theil_sen=float(ts[0] * 10), ts_lo=float(ts[2] * 10), ts_hi=float(ts[3] * 10),
        )
    out["analysis1"]["window_trends_C_per_decade"] = windows

    # ===================================================================
    # ANALYSIS 2 - change-point: continuous piecewise-linear regression
    # ===================================================================
    lo = int(np.ceil(years.min() + TRIM * (years.max() - years.min())))
    hi = int(np.floor(years.max() - TRIM * (years.max() - years.min())))
    taus = np.arange(lo, hi + 1)
    grid = PiecewiseGrid(years, taus)
    best = grid.fit(y)
    sse_lin = models["linear"]["sse"]
    sse_pw = best["sse"]
    sup_F = (sse_lin - sse_pw) / (sse_pw / (n - 3))
    aic_pw, bic_pw = aic_bic(sse_pw, n, 4)               # a, b1, delta, tau
    fitted_pw = pw_predict(years, best["tau"], best["a"], best["b1"], best["delta"])
    resid_pw = pd.Series(y - fitted_pw, index=years.astype(int))

    # SSE profile over candidate break years (shows how sharply the data pin down the break)
    sse_profile = grid.sse_all(y[None, :])[0]

    # ---- (a) null distribution of the sup-F statistic: linear trend + AR(1) noise
    ols_lin = fits["linear"][1]
    phi0 = ar1_phi(pd.Series(ols_lin.resid, index=years.astype(int)))
    sig0 = float(np.std(ols_lin.resid, ddof=2) * np.sqrt(1 - phi0 ** 2))
    mean_lin_all = poly_design(all_years, 1) @ ols_lin.params
    keep = np.isin(all_years, years.astype(int))
    E = simulate_ar1(rng, phi0, sig0, len(all_years), B)
    Y0 = (mean_lin_all + E)[:, keep]
    Q1, _ = np.linalg.qr(poly_design(years, 1))
    sse0 = (Y0 ** 2).sum(axis=1) - ((Y0 @ Q1) ** 2).sum(axis=1)       # linear-model SSE per replicate
    sse_alt = grid.sse_all(Y0).min(axis=1)
    F_null = (sse0 - sse_alt) / (sse_alt / (n - 3))
    p_break = float((np.sum(F_null >= sup_F) + 1) / (B + 1))

    # ---- (b) parametric bootstrap around the fitted piecewise model -> CIs
    phi1 = ar1_phi(resid_pw)
    sig1 = float(np.std(resid_pw, ddof=4) * np.sqrt(1 - phi1 ** 2))
    mean_pw_all = pw_predict(all_years, best["tau"], best["a"], best["b1"], best["delta"])
    E = simulate_ar1(rng, phi1, sig1, len(all_years), B)
    Y1 = (mean_pw_all + E)[:, keep]
    sse_b = grid.sse_all(Y1)
    jb = np.argmin(sse_b, axis=1)
    boot = np.empty((B, 5))                                   # tau, b1, slope_after, delta, level
    curves = np.empty((B, len(all_years)))
    for i in range(B):
        tau = taus[jb[i]]
        coef, *_ = np.linalg.lstsq(pw_design(years, tau), Y1[i], rcond=None)
        boot[i] = [tau, coef[1] * 10, (coef[1] + coef[2]) * 10, coef[2] * 10, coef[0]]
        curves[i] = pw_predict(all_years, tau, *coef)
    bdf = pd.DataFrame(boot, columns=["break_year", "slope_before_C_dec", "slope_after_C_dec", "slope_change_C_dec", "level_at_break"])
    bdf.to_csv(RES / "bootstrap_changepoint.csv", index=False, float_format="%.4f")
    pct = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]

    out["analysis2"] = dict(
        candidate_break_years=[int(lo), int(hi)],
        break_year=best["tau"],
        slope_before_C_per_decade=float(best["b1"] * 10),
        slope_after_C_per_decade=float((best["b1"] + best["delta"]) * 10),
        slope_change_C_per_decade=float(best["delta"] * 10),
        level_at_break_anomaly=float(best["a"]),
        sse_linear=sse_lin, sse_piecewise=sse_pw, rmse_piecewise=float(np.sqrt(sse_pw / n)),
        r2_piecewise=float(1 - sse_pw / np.sum((y - y.mean()) ** 2)),
        sup_F=float(sup_F), p_value_break_bootstrap=p_break,
        null_F_quantiles={"90": float(np.percentile(F_null, 90)), "95": float(np.percentile(F_null, 95)), "99": float(np.percentile(F_null, 99))},
        classical_F_p_value_if_break_year_were_fixed=float(stats.f.sf(sup_F, 1, n - 3)),
        ar1_phi_null=phi0, ar1_phi_alt=phi1,
        aic=float(aic_pw), bic=float(bic_pw),
        ci95=dict(break_year=pct(boot[:, 0]), slope_before=pct(boot[:, 1]), slope_after=pct(boot[:, 2]),
                  slope_change=pct(boot[:, 3])),
        prob_slope_after_gt_before=float(np.mean(boot[:, 2] > boot[:, 1])),
        break_year_bootstrap_median=float(np.median(boot[:, 0])),
        break_year_bootstrap_mode=int(pd.Series(boot[:, 0]).mode().iloc[0]),
        break_between_1970_2000_share=float(np.mean((boot[:, 0] >= 1970) & (boot[:, 0] <= 2000))),
    )
    # model comparison table (all four models on the same 191 years)
    comp = {}
    for name in ["linear", "quadratic", "cubic"]:
        comp[name] = dict(n_params=models[name]["n_params"], rmse=models[name]["rmse"], aic=models[name]["aic"],
                          bic=models[name]["bic"], cv_rmse=cv[name])
    comp["piecewise"] = dict(n_params=4, rmse=float(np.sqrt(sse_pw / n)), aic=float(aic_pw), bic=float(bic_pw), cv_rmse=cv["piecewise"])
    out["model_comparison"] = comp

    # ------------------------------------------------------------ save curves
    grid_df = pd.DataFrame({"year": all_years})
    for name in ["linear", "quadratic", "cubic"]:
        X, ols, hac = fits[name]
        Xg = poly_design(all_years, X.shape[1] - 1)
        grid_df[name] = Xg @ ols.params
        se = np.sqrt(np.einsum("ij,jk,ik->i", Xg, hac.cov_params(), Xg))
        grid_df[name + "_lo"] = grid_df[name] - 1.96 * se
        grid_df[name + "_hi"] = grid_df[name] + 1.96 * se
    # instantaneous warming rate of the quadratic model (deg C / decade) with HAC band
    u_all = (all_years - CENTER) / 100.0
    G = np.column_stack([np.zeros_like(u_all), np.ones_like(u_all), 2.0 * u_all]) / 100.0 * 10.0
    grid_df["quad_rate"] = G @ olsq.params
    se_rate = np.sqrt(np.einsum("ij,jk,ik->i", G, cov, G))
    grid_df["quad_rate_lo"] = grid_df.quad_rate - 1.96 * se_rate
    grid_df["quad_rate_hi"] = grid_df.quad_rate + 1.96 * se_rate
    grid_df["piecewise"] = mean_pw_all
    grid_df["piecewise_lo"] = np.percentile(curves, 2.5, axis=0)
    grid_df["piecewise_hi"] = np.percentile(curves, 97.5, axis=0)
    grid_df = grid_df.merge(ann_all[["year", "anomaly", "t_mean"]], on="year", how="left")
    grid_df.to_csv(RES / "fits.csv", index=False, float_format="%.4f")
    pd.DataFrame({"break_year": taus, "sse": sse_profile}).to_csv(RES / "sse_profile.csv", index=False, float_format="%.5f")

    # ===================================================================
    # Robustness: alternative data-construction choices
    # ===================================================================
    rows = []
    for label, col, start in [
        ("Main series (>=80 % days, gaps filled with TAVG)", "anomaly", 1833),
        ("Strict months (>=90 % days)", "anomaly_strict", 1833),
        ("Recorded daily mean (TAVG) used wherever available (1973+)", "anomaly_tavgfirst", 1833),
        ("No gap filling (drops 25 years: 2000-2024)", "anomaly_nofill", 1833),
        ("Main series, start 1886 (after move to Uccle site)", "anomaly", 1886),
    ]:
        r = run_variant(ann_all, col, start)
        r["variant"] = label
        rows.append(r)
    rob = pd.DataFrame(rows)[["variant", "n_years", "first_year", "linear_slope_C_per_decade", "theil_sen_slope_C_per_decade",
                              "quad_coef_p_value_HAC", "break_year", "slope_before_C_per_decade",
                              "slope_after_C_per_decade", "sup_F"]]
    rob.to_csv(RES / "robustness.csv", index=False, float_format="%.4f")
    out["robustness"] = rob.to_dict(orient="records")

    # -------------------------------------- validation against published values
    cl = json.loads((RES / "cleaning_report.json").read_text())
    a_ = ann_all.set_index("year").t_mean
    out["validation_vs_published"] = {
        "note": "Published values quoted from RMI/KMI-based pages (climat.be; Wallonie 2025 note): "
                "coldest year 1879 about 7.0 C, warmest 2020 and 2022 about 12.2 C, 1961-1990 mean 9.8 C.",
        "mean_1961_1990": dict(ours=cl["annual_reference_1961_1990_degC"], published=9.8),
        "1879": dict(ours=float(a_.loc[1879]), published=7.02),
        "2020": dict(ours=float(a_.loc[2020]), published=12.2),
        "2022": dict(ours=float(a_.loc[2022]), published=12.21),
    }

    (RES / "results.json").write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    main()
