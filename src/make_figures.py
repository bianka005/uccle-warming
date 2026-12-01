"""Generate all figures (PDF for the report/repo, PNG for the website).

Run AFTER src/data_cleaning.py and src/analysis.py:
    python src/make_figures.py

Outputs (in figures/): fig1_trend_models, fig2_changepoint, fig3_warming_rates,
                       fig4_warming_stripes, fig5_data_coverage   (.pdf and .png each)
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

ROOT = Path(__file__).resolve().parents[1]
RES, PROC, FIG = ROOT / "results", ROOT / "data" / "processed", ROOT / "figures"
FIG.mkdir(exist_ok=True)

# ------------------------------------------------------------------ style
mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Inter", "DejaVu Sans"],
    "font.size": 10.5, "axes.titlesize": 12, "axes.labelsize": 10.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.6,
    "legend.frameon": False, "figure.dpi": 110,
    "pdf.fonttype": 42, "ps.fonttype": 42,                  # embed real fonts in the PDF
})
C_DATA, C_LIN, C_QUAD, C_PW, C_INK = "#6b7c8f", "#555555", "#1d6fa5", "#d1495b", "#1b2a3a"
YLAB = "Annual mean temperature anomaly (°C)\nrelative to 1961–1990"


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print("saved", name)


res = json.loads((RES / "results.json").read_text())
fits = pd.read_csv(RES / "fits.csv")
boot = pd.read_csv(RES / "bootstrap_changepoint.csv")
ann = pd.read_csv(PROC / "uccle_annual.csv")
obs = fits.dropna(subset=["anomaly"])
A1, A2 = res["analysis1"], res["analysis2"]

# ======================================================== Figure 1: trend models
fig, ax = plt.subplots(figsize=(9, 5.2))
ax.axhline(0, color="k", lw=0.6, alpha=0.5)
ax.plot(obs.year, obs.anomaly, "o", ms=3.6, color=C_DATA, alpha=0.85, label="Annual mean (191 years)")
ax.fill_between(fits.year, fits.quadratic_lo, fits.quadratic_hi, color=C_QUAD, alpha=0.18, lw=0)
ax.plot(fits.year, fits.quadratic, color=C_QUAD, lw=2.2, label="Quadratic fit (95 % HAC band)")
ax.fill_between(fits.year, fits.linear_lo, fits.linear_hi, color=C_LIN, alpha=0.15, lw=0)
ax.plot(fits.year, fits.linear, color=C_LIN, lw=1.8, ls="--",
        label=f"Linear fit: {A1['window_trends_C_per_decade']['1833-2025']['slope']:+.3f} °C/decade")
for yr, txt, xt, yt in [(1879, "1879 (coldest)", 1879, -2.38), (2022, "2022 (warmest)", 2004, 2.42)]:
    v = float(obs.loc[obs.year == yr, "anomaly"].iloc[0])
    ax.annotate(txt, (yr, v), (xt, yt), ha="center", fontsize=9, color=C_INK,
                arrowprops=dict(arrowstyle="-", lw=0.6, color=C_INK))
ax.set_ylim(-2.85, 2.6)
ax.set_xlabel("Year")
ax.set_ylabel(YLAB)
ax.set_title("Uccle (Brussels): annual temperature, 1833–2025 — linear vs quadratic trend", loc="left", fontweight="bold")
ax.legend(loc="upper left")
ax.set_xlim(1830, 2028)
ax.text(0.995, 0.02, "Data: NOAA GHCN-Daily BE000006447 (RMI/KMI)  ·  2006 and 2015 excluded (too many gaps)",
        transform=ax.transAxes, ha="right", fontsize=7.5, color="#666")
save(fig, "fig1_trend_models")

# =================================================== Figure 2: change-point model
fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.5, 4.9), gridspec_kw=dict(width_ratios=[1.75, 1]))
tau = A2["break_year"]
lo, hi = A2["ci95"]["break_year"]
ax.axvspan(lo, hi, color=C_PW, alpha=0.10, lw=0, label=f"95 % bootstrap interval for break year\n({lo:.0f}–{hi:.0f})")
ax.axhline(0, color="k", lw=0.6, alpha=0.5)
ax.plot(obs.year, obs.anomaly, "o", ms=3.4, color=C_DATA, alpha=0.8)
ax.fill_between(fits.year, fits.piecewise_lo, fits.piecewise_hi, color=C_PW, alpha=0.18, lw=0)
ax.plot(fits.year, fits.piecewise, color=C_PW, lw=2.3,
        label=f"Piecewise-linear fit\nbefore {tau:.0f}: {A2['slope_before_C_per_decade']:+.2f} °C/decade\n"
              f"after {tau:.0f}: {A2['slope_after_C_per_decade']:+.2f} °C/decade")
ax.axvline(tau, color=C_PW, lw=1, ls=":")
ax.set_xlabel("Year")
ax.set_ylabel(YLAB)
ax.set_title("(a) Hockey-stick model with unknown break year", loc="left", fontweight="bold")
ax.legend(loc="upper left", fontsize=8.8)
ax.set_xlim(1830, 2028)

bins = np.arange(1860, 2000, 4)
bx.hist(boot.break_year.clip(upper=1996), bins=np.arange(1858, 2002, 4), color=C_PW, alpha=0.75, edgecolor="white", lw=0.5)
bx.axvline(tau, color=C_INK, lw=1.4)
bx.axvline(lo, color=C_INK, lw=1, ls="--")
bx.axvline(hi, color=C_INK, lw=1, ls="--")
bx.set_xlabel("Estimated break year in a bootstrap replicate")
bx.set_ylabel("Number of replicates (of 2000)")
bx.set_title("(b) How well is the break year determined?", loc="left", fontweight="bold")
bx.text(0.03, 0.95, f"best estimate {tau:.0f}\nmedian {A2['break_year_bootstrap_median']:.0f}\n"
        f"sup-F = {A2['sup_F']:.1f}; no null\nsimulation reached it", transform=bx.transAxes, va="top", fontsize=8.8)
bx.text(0.995, -0.2, "Break years are searched between 1862 and 1996 only.", transform=bx.transAxes,
        ha="right", fontsize=7.5, color="#666")
fig.tight_layout()
save(fig, "fig2_changepoint")

# ===================================================== Figure 3: warming rates
fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.5, 4.7), gridspec_kw=dict(width_ratios=[1.15, 1]))
ax.fill_between(fits.year, fits.quad_rate_lo, fits.quad_rate_hi, color=C_QUAD, alpha=0.2, lw=0,
                label="95 % HAC band")
ax.plot(fits.year, fits.quad_rate, color=C_QUAD, lw=2.2, label="Quadratic model")
ax.axhline(0, color="k", lw=0.6, alpha=0.6)
rates = A1["quadratic_rate_C_per_decade"]
for k in ["1900", "1950", "2000", "2025"]:
    v_ = rates[k]["rate"]
    ax.plot(int(k), v_, "o", color=C_INK, ms=5)
    ax.annotate(f"{k}: {v_:.2f}", (int(k), v_), (-4, 9), textcoords="offset points", ha="center", fontsize=8.5)
ax.legend(loc="upper left")
ax.set_xlabel("Year")
ax.set_ylabel("Instantaneous warming rate (°C per decade)")
ax.set_title("(a) Warming rate implied by the quadratic model", loc="left", fontweight="bold")
ax.set_xlim(1830, 2030)

win_order = ["1833-1900", "1900-1975", "1833-2025", "1900-2025", "1950-2025", "1975-2025"]
W = A1["window_trends_C_per_decade"]
ypos = np.arange(len(win_order))[::-1]
for yp, k in zip(ypos, win_order):
    w = W[k]
    col = C_PW if k == "1975-2025" else C_QUAD
    bx.errorbar(w["slope"], yp, xerr=[[w["slope"] - w["lo"]], [w["hi"] - w["slope"]]], fmt="o", color=col,
                capsize=4, lw=1.8, ms=6)
    bx.text(0.56, yp, f"{w['slope']:+.2f}", va="center", fontsize=9)
bx.axvline(0, color="k", lw=0.6, alpha=0.6)
bx.set_yticks(ypos)
bx.set_yticklabels([k.replace("-", "–") for k in win_order])
bx.set_xlim(-0.25, 0.65)
bx.set_xlabel("Linear trend (°C per decade) with 95 % HAC interval")
bx.set_title("(b) Trend in different periods", loc="left", fontweight="bold")
bx.grid(axis="y", alpha=0)
fig.tight_layout()
save(fig, "fig3_warming_rates")

# ===================================================== Figure 4: warming stripes
fig, ax = plt.subplots(figsize=(11, 2.9))
full = pd.DataFrame({"year": np.arange(1833, 2026)}).merge(ann[["year", "anomaly"]], on="year", how="left")
vmax = np.nanmax(np.abs(full.anomaly))
cmap = plt.get_cmap("RdBu_r").copy()
cmap.set_bad("#d9d9d9")
ax.imshow(np.ma.masked_invalid(full.anomaly.values)[None, :], aspect="auto", cmap=cmap,
          norm=TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax), extent=[1832.5, 2025.5, 0, 1])
ax.set_yticks([])
ax.set_xticks(np.arange(1840, 2030, 20))
ax.grid(False)
for s in ax.spines.values():
    s.set_visible(False)
ax.set_title("Warming stripes – Uccle (Brussels), 1833–2025: each stripe is one year (grey = excluded: 2006, 2015)",
             loc="left", fontsize=10.5, fontweight="bold")
sm = mpl.cm.ScalarMappable(norm=TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax), cmap=cmap)
cb = fig.colorbar(sm, ax=ax, orientation="horizontal", pad=0.22, fraction=0.09, aspect=45)
cb.set_label("Annual anomaly relative to 1961–1990 (°C)")
save(fig, "fig4_warming_stripes")

# ======================================================= Figure 5: data coverage
raw = pd.read_csv(ROOT / "data" / "raw" / "ghcnd_BE000006447_raw.csv", parse_dates=["DATE"])
raw["year"] = raw.DATE.dt.year
cov = raw.groupby("year")[["TMAX", "TMIN", "TAVG"]].count()
cov = cov[cov.index <= 2025]                      # 2026 is incomplete
cov.loc[cov.index < 1973, "TAVG"] = np.nan        # TAVG does not exist before 1973 (not "zero days")
fig, ax = plt.subplots(figsize=(9.5, 4.2))
ax.plot(cov.index, cov.TMAX, color=C_PW, lw=1.5, label="TMAX (daily maximum)")
ax.plot(cov.index, cov.TMIN, color=C_QUAD, lw=1.5, label="TMIN (daily minimum)")
ax.plot(cov.index, cov.TAVG, color="#2a9d8f", lw=1.8, label="TAVG (daily mean; exists only from 1973)")
ax.axhline(365 * 0.8, color="k", lw=0.8, ls=":")
ax.text(1836, 365 * 0.8 + 6, "80 % of a year", fontsize=8)
ax.set_ylim(0, 380)
ax.set_xlabel("Year")
ax.set_ylabel("Number of days with a valid value")
ax.set_title("Data coverage of the raw GHCN-Daily record for Uccle", loc="left", fontweight="bold")
ax.legend(loc="lower left")
save(fig, "fig5_data_coverage")
