"""Clean the raw GHCN-Daily Uccle record and build monthly + annual series.

Input : data/raw/ghcnd_BE000006447_raw.csv   (daily TAVG, TMAX, TMIN in deg C)
Output: data/processed/uccle_daily_clean.csv
        data/processed/uccle_monthly.csv
        data/processed/uccle_annual.csv
        results/cleaning_report.json

Every decision below is also written to the cleaning report so that numbers
quoted in the README and on the website can be traced back to this script.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "ghcnd_BE000006447_raw.csv"
PROC = ROOT / "data" / "processed"
RES = ROOT / "results"

MIN_DAYS_FRACTION = 0.80           # main rule: a month is kept if >= 80 % of its days have a value
STRICT_FRACTION = 0.90             # stricter rule, used only in the robustness check
BASE_START, BASE_END = 1961, 1990  # WMO climate-normal period used for anomalies
LAST_COMPLETE_YEAR = 2025          # 2026 is incomplete (data end on 1 Nov 2026)


def main() -> None:
    PROC.mkdir(parents=True, exist_ok=True)
    RES.mkdir(parents=True, exist_ok=True)
    rep: dict = {}

    # ------------------------------------------------------------------ load
    df = pd.read_csv(RAW, parse_dates=["DATE"])
    rep["rows_raw"] = int(len(df))
    rep["first_date"] = str(df.DATE.min().date())
    rep["last_date"] = str(df.DATE.max().date())
    rep["duplicate_dates"] = int(df.DATE.duplicated().sum())
    df = df.drop_duplicates("DATE").sort_values("DATE").set_index("DATE")
    rep["missing_values_raw"] = {c: int(df[c].isna().sum()) for c in ["TAVG", "TMAX", "TMIN"]}

    # calendar days for which the file has no row at all
    full = pd.date_range(df.index.min(), df.index.max(), freq="D")
    rep["calendar_days_without_row"] = int(len(full) - len(df))
    df = df.reindex(full)
    df.index.name = "DATE"

    # -------------------------------------------------- physical plausibility
    cols = ["TAVG", "TMAX", "TMIN"]
    bad_range = ((df[cols] < -40) | (df[cols] > 50)).any(axis=1)
    rep["out_of_physical_range_days"] = int(bad_range.sum())
    df.loc[bad_range, cols] = np.nan

    # TMAX must be >= TMIN. Violations are measurement/transcription errors and
    # we cannot know which of the two values is wrong -> remove both.
    inconsistent = df.TMAX < df.TMIN
    rep["tmax_below_tmin_days"] = int(inconsistent.sum())
    rep["tmax_below_tmin_years"] = sorted({int(y) for y in df.index[inconsistent].year})
    df.loc[inconsistent, ["TMAX", "TMIN"]] = np.nan

    # ------------------------------------------------ daily mean temperature
    # TAVG exists only from 1973, TMAX/TMIN exist for the whole record, so the
    # primary definition must be the mid-range (TMAX+TMIN)/2 for consistency.
    df["T_mid"] = (df.TMAX + df.TMIN) / 2
    both = df.dropna(subset=["T_mid", "TAVG"])
    diff = both.T_mid - both.TAVG
    offset = float(diff.mean())                       # mid-range minus recorded mean
    rep["days_with_both_definitions"] = int(len(both))
    rep["midrange_minus_tavg_mean_degC"] = round(offset, 4)
    rep["midrange_minus_tavg_sd_degC"] = round(float(diff.std()), 4)

    # Gap filling: if TMAX or TMIN is missing but TAVG exists, convert TAVG to
    # the mid-range scale by adding the measured offset (keeps the series homogeneous).
    df["T_filled"] = df.T_mid
    fill = df.T_mid.isna() & df.TAVG.notna()
    df.loc[fill, "T_filled"] = df.loc[fill, "TAVG"] + offset
    rep["days_filled_from_tavg"] = int(fill.sum())
    rep["days_without_any_temperature"] = int(df.T_filled.isna().sum())

    # sensitivity series 1 (no filling at all): used only to test robustness
    df["T_nofill"] = df.T_mid
    # sensitivity series 2: use the recorded daily mean (TAVG, converted to the mid-range scale)
    # wherever it exists (1973 onwards), mid-range before that
    df["T_tavgfirst"] = df.T_mid
    has_tavg = df.TAVG.notna()
    df.loc[has_tavg, "T_tavgfirst"] = df.loc[has_tavg, "TAVG"] + offset
    df.reset_index().to_csv(PROC / "uccle_daily_clean.csv", index=False, float_format="%.2f")

    # ---------------------------------------------------------- monthly means
    key = [df.index.year.rename("year"), df.index.month.rename("month")]

    def monthly(col: str, frac: float = MIN_DAYS_FRACTION) -> pd.DataFrame:
        g = df[col].groupby(key)
        out = pd.DataFrame({"t_mean": g.mean(), "n_valid": g.count()})
        out["n_days"] = df[col].groupby(key).size()
        out["coverage"] = out.n_valid / out.n_days
        out.loc[out.coverage < frac, "t_mean"] = np.nan
        return out.reset_index()

    mon = monthly("T_filled")
    mon_nf = monthly("T_nofill").rename(columns={"t_mean": "t_mean_nofill"})
    mon_tf = monthly("T_tavgfirst").rename(columns={"t_mean": "t_mean_tavgfirst"})
    mon_st = monthly("T_filled", STRICT_FRACTION).rename(columns={"t_mean": "t_mean_strict"})
    mon = mon.merge(mon_nf[["year", "month", "t_mean_nofill"]], on=["year", "month"])
    mon = mon.merge(mon_st[["year", "month", "t_mean_strict"]], on=["year", "month"])
    mon = mon.merge(mon_tf[["year", "month", "t_mean_tavgfirst"]], on=["year", "month"])
    rep["months_total"] = int(len(mon))
    rep["months_dropped_low_coverage"] = int(mon.t_mean.isna().sum())

    # monthly anomalies vs. the 1961-1990 climatology of the same calendar month
    base = mon[(mon.year >= BASE_START) & (mon.year <= BASE_END)]
    clim = base.groupby("month").t_mean.mean().rename("clim_1961_1990")
    mon = mon.merge(clim, on="month")
    mon["anomaly"] = mon.t_mean - mon.clim_1961_1990
    mon = mon.sort_values(["year", "month"]).reset_index(drop=True)
    mon.to_csv(PROC / "uccle_monthly.csv", index=False, float_format="%.4f")

    # ----------------------------------------------------------- annual means
    ann = mon.groupby("year").agg(
        t_mean=("t_mean", "mean"), n_months=("t_mean", "count"),
        t_mean_nofill=("t_mean_nofill", "mean"), n_months_nofill=("t_mean_nofill", "count"),
        t_mean_strict=("t_mean_strict", "mean"), n_months_strict=("t_mean_strict", "count"),
        t_mean_tavgfirst=("t_mean_tavgfirst", "mean"), n_months_tavgfirst=("t_mean_tavgfirst", "count"),
    ).reset_index()
    ann.loc[ann.n_months < 12, "t_mean"] = np.nan             # need all 12 months
    ann.loc[ann.n_months_nofill < 12, "t_mean_nofill"] = np.nan
    ann.loc[ann.n_months_strict < 12, "t_mean_strict"] = np.nan
    ann.loc[ann.n_months_tavgfirst < 12, "t_mean_tavgfirst"] = np.nan
    ann = ann[ann.year <= LAST_COMPLETE_YEAR].copy()
    ref = ann[(ann.year >= BASE_START) & (ann.year <= BASE_END)].t_mean.mean()
    ann["anomaly"] = ann.t_mean - ref
    inbase = (ann.year >= BASE_START) & (ann.year <= BASE_END)
    ann["anomaly_nofill"] = ann.t_mean_nofill - ann[inbase].t_mean_nofill.mean()
    ann["anomaly_strict"] = ann.t_mean_strict - ann[inbase].t_mean_strict.mean()
    ann["anomaly_tavgfirst"] = ann.t_mean_tavgfirst - ann[inbase].t_mean_tavgfirst.mean()
    rep["annual_reference_1961_1990_degC"] = round(float(ref), 3)
    rep["years_total"] = int(len(ann))
    rep["years_valid"] = int(ann.t_mean.notna().sum())
    rep["years_invalid"] = [int(y) for y in ann.year[ann.t_mean.isna()]]
    rep["years_valid_nofill"] = int(ann.t_mean_nofill.notna().sum())
    rep["years_valid_strict_90pct"] = int(ann.t_mean_strict.notna().sum())
    rep["years_valid_tavgfirst"] = int(ann.t_mean_tavgfirst.notna().sum())
    rep["years_missing_in_nofill_variant_since_2000"] = [int(y) for y in ann.year[ann.t_mean_nofill.isna() & (ann.year >= 2000)]]
    rep["first_valid_year"] = int(ann.year[ann.t_mean.notna()].min())
    rep["last_valid_year"] = int(ann.year[ann.t_mean.notna()].max())
    ann.to_csv(PROC / "uccle_annual.csv", index=False, float_format="%.4f")

    # simple outlier screen: |z| > 3 relative to a centred 21-year rolling mean
    s = ann.set_index("year").t_mean.dropna()
    dev = s - s.rolling(21, center=True, min_periods=11).mean()
    z = dev / dev.std()
    rep["annual_outliers_abs_z_gt_3"] = {int(k): round(float(v), 2) for k, v in z[z.abs() > 3].items()}
    rep["annual_coldest"] = {"year": int(s.idxmin()), "t_mean_degC": round(float(s.min()), 2)}
    rep["annual_warmest"] = {"year": int(s.idxmax()), "t_mean_degC": round(float(s.max()), 2)}

    (RES / "cleaning_report.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
