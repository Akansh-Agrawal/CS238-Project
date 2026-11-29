"""
baseline1_rule.py -- rule-based (belief-free) baseline for "Watt Comes Next?".

The policy only uses what the agent can observe:
    hour tau, SoC x, alert budget k, last residual r, last price, last alert y.
No HMM, no belief. Thresholds/hours are fit on a chronological TRAIN split
(default first 75% of days ~ 9 of 12 months) and evaluated on the TEST split
(last 25% ~ 3 months) by replaying real days.

Timing convention (matches the POMDP):
    at hour t the agent picks (u_t, q_t) from o_{t-1}; then the environment
    reveals o_t = (r_t, price_t, y_t) which the agent uses at t+1.

Usage:
    python baseline1_rule.py --load load_*.csv --fcst fcst_*.csv
    python baseline1_rule.py --load a.csv b.csv --fcst c.csv d.csv --train-frac 0.75

Set DEFS_MODULE below to the filename (without .py) of your POMDP definitions file.
"""
from __future__ import annotations

import argparse
import tempfile
import os
from pathlib import Path
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

DEFS_MODULE = "definitions"  # definitions.py, keep in the same folder
defs = __import__(DEFS_MODULE)
Regime, Batt, State, Action, Params = (
    defs.Regime, defs.Batt, defs.State, defs.Action, defs.Params)
build_hourly, label_regimes, reward, battery_step = (
    defs.build_hourly, defs.label_regimes, defs.reward, defs.battery_step)


# ----------------------------------------------------------------------------
# Data helpers
# ----------------------------------------------------------------------------
def _concat_csvs(paths: list[str]) -> str:
    """Concatenate several CSVs (e.g. one per month) into one temp file."""
    if len(paths) == 1:
        return paths[0]
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    fd, out = tempfile.mkstemp(suffix=".csv")
    os.close(fd)
    df.to_csv(out, index=False)
    return out


def complete_days(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only days with 24 hourly rows (drops partial / DST-odd days)."""
    d = pd.Series(df.index.date, index=df.index)
    cnt = d.map(d.value_counts())
    return df[cnt == 24]


def split_days(df: pd.DataFrame, train_frac: float):
    if not 0.0 < train_frac < 1.0:
        raise ValueError("train_frac must be strictly between 0 and 1")
    days = np.array(sorted(set(df.index.date)))
    cut = int(len(days) * train_frac)
    tr, te = set(days[:cut]), set(days[cut:])
    mask = pd.Series(df.index.date, index=df.index)
    return df[mask.isin(tr)], df[mask.isin(te)]


# ----------------------------------------------------------------------------
# Rule-based policy
# ----------------------------------------------------------------------------
@dataclass
class RuleBasedPolicy:
    n_peak: int = 5          # number of peak hours (discharge window)
    n_charge: int = 6        # number of cheapest/lowest-load hours (charge window)
    precharge_hours: int = 3 # hours before peak window start to top up
    reserve_floor: int = 1   # keep this many SoC levels in reserve unless stressed
    alert_ttl: int = 2       # hours an alert stays trusted
    use_alerts: bool = True  # False -> baseline1a (never buys an alert, q=0)
    # fit from train:
    peak_hours: set = field(default_factory=set)
    charge_hours: set = field(default_factory=set)
    precharge_set: set = field(default_factory=set)
    resid_hi: float = 0.03
    resid_lo: float = 0.015
    price_hi: float = 200.0
    # episode state
    last_r: float = 0.0
    last_price: float = 0.0
    last_y: int | None = None
    y_age: int = 99

    def fit(self, train: pd.DataFrame):
        prof = train.groupby("hour")["load"].mean().sort_values()
        self.charge_hours = set(prof.index[: self.n_charge])
        self.peak_hours = set(prof.index[-self.n_peak:])
        start = min(self.peak_hours)
        self.precharge_set = {(start - i) % 24
                              for i in range(1, self.precharge_hours + 1)}
        self.resid_hi = float(train["resid"].quantile(0.90))
        self.resid_lo = float(train["resid"].quantile(0.75))
        self.price_hi = float(train["price"].quantile(0.90))
        return self

    def reset_day(self):
        self.last_r, self.last_price = 0.0, 0.0
        self.last_y, self.y_age = None, 99

    def observe(self, r: float, price: float, y: int | None):
        self.last_r, self.last_price = r, price
        self.y_age += 1
        if y is not None:
            self.last_y, self.y_age = y, 0

    def act(self, x: int, k: int, tau: int, n_levels: int) -> Action:
        alert_stress = (self.last_y is not None and self.y_age < self.alert_ttl
                        and self.last_y == int(Regime.HIGH_DEMAND))
        stressed = (alert_stress or self.last_r > self.resid_hi
                    or self.last_price > self.price_hi)
        ramping = self.last_r > self.resid_lo

        # --- alert rule: ambiguous signal near/in the peak window, budget left
        near_peak = tau in self.peak_hours or tau in self.precharge_set
        q = int(self.use_alerts and k > 0 and near_peak and ramping and not stressed
                and self.y_age >= self.alert_ttl)

        # --- battery rule
        if stressed and x > 0:
            u = Batt.DISCHARGE
        elif tau in self.peak_hours and x > self.reserve_floor:
            u = Batt.DISCHARGE
        elif (tau in self.charge_hours or tau in self.precharge_set) \
                and x < n_levels - 1 and not ramping:
            u = Batt.CHARGE
        else:
            u = Batt.HOLD
        return Action(u, q)


# ----------------------------------------------------------------------------
# Replay evaluator
# ----------------------------------------------------------------------------
def run_day(day: pd.DataFrame, pol: RuleBasedPolicy, p: Params,
            load_scale: float, rng: np.random.Generator, x0: int, *, trace=None):
    pol.reset_day()
    x, k = x0, p.k0
    tot = dict(cost=0.0, energy_cost=0.0, unserved=0.0, alerts=0)
    for ts, row in day.iterrows():
        tau, z = int(row["hour"]), Regime(int(row["z"]))
        a = pol.act(x, k, tau, p.n_levels)
        load = row["load"] / load_scale
        rew, info = reward(
            State(x, z, tau, k), a, load, row["price"], p, load_scale
        )
        tot["cost"] += -rew
        tot["energy_cost"] += row["price"] * info["m"] * load_scale
        tot["unserved"] += info["U"] * load_scale
        tot["alerts"] += a.q
        if trace is not None:
            trace.append(dict(hour=tau, level=x, next_level=info["x_next"],
                              action=a.u.name, alert=a.q, unserved=info["U"]))
        x, k = info["x_next"], info["k_next"]
        # emit o_t, used at t+1
        y = None
        if a.q:
            y = int(z) if rng.random() > p.eps else int(rng.choice(
                [i for i in range(3) if i != int(z)]))
        pol.observe(float(row["resid"]), float(row["price"]), y)
    return tot


def evaluate(df: pd.DataFrame, pol: RuleBasedPolicy, p: Params,
             load_scale: float, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for d, day in df.groupby(df.index.date):
        t = run_day(day, pol, p, load_scale, rng, x0=p.n_levels // 2)
        t["date"] = d
        t["n_highdemand_hours"] = int((day["z"] == int(Regime.HIGH_DEMAND)).sum())
        rows.append(t)
    result = pd.DataFrame(rows).set_index("date")
    result["cost_per_avg_load_unit"] = result["cost"] / load_scale
    result["energy_cost_per_avg_load_unit"] = result["energy_cost"] / load_scale
    result["unserved_per_avg_load_unit"] = result["unserved"] / load_scale
    return result


def summarize(name: str, res: pd.DataFrame):
    print(f"\n[{name}] days={len(res)}")
    print("  normalized benchmark metrics (per training-period mean load, MW):")
    print(f"  mean cost/day      : {res['cost_per_avg_load_unit'].mean():10.4f}")
    print(f"  mean energy cost   : {res['energy_cost_per_avg_load_unit'].mean():10.4f}")
    print(f"  mean unserved/day  : {res['unserved_per_avg_load_unit'].mean():10.6f}")
    print(f"  CAISO-scaled modeled cost/day (not a local bill): "
          f"{res['cost'].mean():,.2f}")
    print(f"  mean alerts/day    : {res['alerts'].mean():10.2f}")
    hd = res[res["n_highdemand_hours"] > 0]
    if len(hd):
        print(f"  on high-demand days ({len(hd)}): normalized cost "
              f"{hd['cost_per_avg_load_unit'].mean():.4f}, normalized unserved "
              f"{hd['unserved_per_avg_load_unit'].mean():.6f}")


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    data = Path(__file__).resolve().parent.parent / "data"   # CS238-Project/data
    ap.add_argument("--load", nargs="+", help="5-min load CSV(s)",
                    default=[str(data / "caiso_load_2025-11_to_2026-11.csv")])
    ap.add_argument("--fcst", nargs="+", help="hourly forecast CSV(s)",
                    default=[str(data / "caiso_load_forecast_2025-11_to_2026-11_complete.csv")])
    ap.add_argument(
        "--price",
        default=str(data / "caiso_lmp_rt_5min_2025-11_to_2026-11_complete.csv"),
        help="Complete CAISO 5-minute real-time LMP CSV",
    )
    ap.add_argument(
        "--price-location",
        choices=["average", *defs.PRICE_LOCATIONS],
        default="average",
        help="Use the equal three-hub proxy or one CAISO trading hub",
    )
    ap.add_argument("--train-frac", type=float, default=0.75)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--variant", choices=["a", "b", "both"], default="both",
                    help="a: never alert (q=0), b: buys alerts (q=1), both: run both")
    ap.add_argument(
        "--out",
        default=str(data.parent / "results" / "baseline1_results.csv"),
    )
    args = ap.parse_args()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)

    df = build_hourly(
        _concat_csvs(args.load), _concat_csvs(args.fcst), args.price,
        args.price_location,
    )
    defs.check_coverage(df)
    df = complete_days(df)
    train_unlabeled, _ = split_days(df, args.train_frac)
    thresholds = defs.fit_regime_thresholds(train_unlabeled)
    df["z"] = label_regimes(df, thresholds)
    train, test = split_days(df, args.train_frac)
    print(f"train: {train.index.min()} -> {train.index.max()} "
          f"({len(set(train.index.date))} days)")
    print(f"test : {test.index.min()} -> {test.index.max()} "
          f"({len(set(test.index.date))} days)")

    p = Params()
    load_scale = float(train["load"].mean())   # normalise so avg load = 1 unit
    variants = {"a": ("baseline1a (q=0, never alert)", False),
                "b": ("baseline1b (q=1, buys alerts)", True)}
    chosen = ["a", "b"] if args.variant == "both" else [args.variant]
    stem, ext = os.path.splitext(args.out)
    for v in chosen:
        name, use = variants[v]
        pol = RuleBasedPolicy(use_alerts=use).fit(train)
        print(f"\n===== {name} =====")
        print(f"peak hours {sorted(pol.peak_hours)}, charge hours "
              f"{sorted(pol.charge_hours)}, resid_hi {pol.resid_hi:.4f}")
        res_tr = evaluate(train, pol, p, load_scale, args.seed)
        res_te = evaluate(test, pol, p, load_scale, args.seed)
        summarize("TRAIN", res_tr)
        summarize("TEST", res_te)
        out = f"{stem}_{v}{ext}"
        res_te.to_csv(out)
        print(f"saved per-day test results -> {out}")

if __name__ == "__main__":
    main()
