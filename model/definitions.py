"""
POMDP definitions for "Watt Comes Next?" (CS238 project).

State  s=(x, z, tau, k)   x: SoC level, z: HIDDEN regime, tau: hour, k: alerts left
Action a=(u, q)           u: charge/hold/discharge, q: buy alert (needs k>0)
Obs    o=(r, price, y)    r: load residual, price: RT price, y: alert (if q=1)
Reward R = -(price*m + lam*U + kappa*q), with load scaled to physical MWh

Changes vs v1
  * battery step = 0.08 of average load per level (was 1.0 = whole load), so
    one discharge cannot erase a shortage and hedging actually matters
  * kappa 5 -> 50 (alerts no longer almost free); sweep it
  * day-ahead forecast only (no same-day revisions -> no leakage)
  * regime thresholds are fit on TRAIN and reused on test (data-driven, so
    HIGH_DEMAND is not accidentally empty); regime_counts() reports frequency
  * ramp computed on a true hourly grid (gaps no longer corrupt diff)
  * belief_update can use the price likelihood
  * next_state() added: one sampled step of the dynamics
Load is normalized by the training-period mean; reward accounting converts
normalized energy back to MWh using that mean.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum

import numpy as np
import pandas as pd

TZ = "America/Los_Angeles"
PRICE_LOCATIONS = (
    "TH_NP15_GEN-APND",
    "TH_SP15_GEN-APND",
    "TH_ZP26_GEN-APND",
)


# ----------------------------------------------------------------------------
# 1. State / action / observation
# ----------------------------------------------------------------------------
class Regime(IntEnum):          # hidden z_t
    # HIGH_DEMAND is a PROXY: load/forecast alone cannot prove a supply
    # shortage. Rename to SCARCITY only with reserve/price/EEA ground truth.
    NORMAL = 0
    RAMP = 1
    HIGH_DEMAND = 2


class Batt(IntEnum):            # u_t
    DISCHARGE = -1
    HOLD = 0
    CHARGE = 1


@dataclass(frozen=True)
class State:
    x: int          # battery SoC level, 0..n_levels-1 (observed)
    z: Regime       # hidden regime
    tau: int        # hour of day 0..23 (observed)
    k: int          # remaining alert budget (observed)


@dataclass(frozen=True)
class Action:
    u: Batt         # battery action
    q: int          # 1 = buy alert (only legal if k > 0)


@dataclass(frozen=True)
class Obs:
    r: float        # residual: (load - day-ahead forecast) / forecast
    price: float    # real-time price $/MWh
    y: int | None   # alert: reported regime if q=1 else None


# ----------------------------------------------------------------------------
# 2. Environment parameters + dynamics + reward
# ----------------------------------------------------------------------------
@dataclass
class Params:
    n_levels: int = 6               # SoC levels 0..5
    batt_step_mwh: float = 0.08     # normalized avg-hourly-load units per level
    eta: float = 0.92               # one-way efficiency
    k0: int = 3                     # alerts per day
    kappa: float = 50.0             # alert cost (sweep this)
    lam: float = 500.0              # $/MWh unserved energy (VoLL-like)
    eps: float = 0.1                # alert error prob
    load_first: bool = False        # require a full charging step from surplus after serving native load
    # purchase cap per regime as fraction of the hour's load. PLACEHOLDERS.
    # HIGH_DEMAND < 1 means you cannot buy your full need -> unserved energy.
    cap_frac: dict = field(default_factory=lambda: {
        Regime.NORMAL: 1.5, Regime.RAMP: 1.2, Regime.HIGH_DEMAND: 0.9})


def battery_step(x: int, u: Batt, p: Params):
    """Returns (x_next, grid_delta). grid_delta>0 = extra draw from grid
    (charging, includes losses), <0 = energy supplied to load (discharging)."""
    if u == Batt.CHARGE and x < p.n_levels - 1:
        return x + 1, p.batt_step_mwh / p.eta
    if u == Batt.DISCHARGE and x > 0:
        return x - 1, -p.batt_step_mwh * p.eta
    return x, 0.0                    # hold, or action blocked by limits


def settle_dispatch(x: int, u: Batt, load: float, cap: float, p: Params):
    """Return the settled battery level, purchase, and native load unserved.

    Charging is a full discrete step or is curtailed. In load-first mode the
    step must fit in the surplus after native load has been served.
    """
    x_next, delta = battery_step(x, u, p)
    charge_limit = max(0., cap - load) if p.load_first else cap
    if delta > charge_limit:
        x_next, delta = x, 0.
    need = max(0., load + delta)
    purchased = min(need, cap)
    return x_next, purchased, need - purchased


def reward(s: State, a: Action, load_mwh: float, price: float,
           p: Params, load_scale: float = 1.0) -> tuple[float, dict]:
    """Return negative modeled cost in dollars for one hourly step.

    ``load_mwh`` is normalized by the training-period mean; ``load_scale``
    converts energy terms back to physical MWh. Alert cost is already dollars.
    """
    if a.q and s.k <= 0:
        raise ValueError("alert not allowed with k=0")
    if load_scale <= 0:
        raise ValueError("load_scale must be positive")
    cap = p.cap_frac[s.z] * load_mwh
    x_next, m, U = settle_dispatch(s.x, a.u, load_mwh, cap, p)
    r = -(price * m * load_scale
          + p.lam * U * load_scale
          + p.kappa * a.q)
    return r, dict(m=m, U=U, x_next=x_next, k_next=s.k - a.q)


def time_bin(tau: int, bins=((0, 6), (6, 12), (12, 18), (18, 24))):
    for lo, hi in bins:
        if lo <= tau < hi:
            return (lo, hi)
    raise ValueError(tau)


def next_state(s: State, a: Action, T: dict, rng: np.random.Generator,
               p: Params | None = None) -> State:
    """Sample s' = (x', z', tau+1, k-q). x', k' are deterministic given (s,a);
    only z' is random, drawn from the time-of-day Markov chain."""
    x_next, _ = battery_step(s.x, a.u, p or Params())
    Tm = T[time_bin(s.tau)]
    z_next = Regime(int(rng.choice(3, p=Tm[int(s.z)])))
    return State(x_next, z_next, (s.tau + 1) % 24, s.k - a.q)


# ----------------------------------------------------------------------------
# 3. Data -> hourly residual -> regime labels
# ----------------------------------------------------------------------------
def _to_local(d: pd.DataFrame, cols) -> None:
    for c in cols:
        d[c] = pd.to_datetime(d[c], utc=True).dt.tz_convert(TZ)


def build_hourly(load_csv: str, fcst_csv: str,
                 price_csv: str | None = None,
                 price_location: str = "average",
                 day_ahead_only: bool = True) -> pd.DataFrame:
    load = pd.read_csv(load_csv)
    fc = pd.read_csv(fcst_csv)
    _to_local(load, ["Interval Start"])
    _to_local(fc, ["Interval Start", "Publish Time"])

    # 5-min load -> hourly mean on a complete hourly grid (gaps become NaN)
    hl = (load.set_index("Interval Start")["Load"]
              .resample("1h").mean().rename("load"))

    if day_ahead_only:   # forecast must be published before local midnight of delivery day
        day0 = fc["Interval Start"].dt.normalize()
        keep = fc["Publish Time"] <= day0
        print(f"forecast rows dropped (not day-ahead): {(~keep).sum()} / {len(fc)}")
        fc = fc[keep]
    fc = (fc.sort_values("Publish Time")
            .drop_duplicates("Interval Start", keep="last")
            .set_index("Interval Start")["Load Forecast"].rename("fcst"))

    series = [hl, fc]
    if price_csv is not None:
        prices = pd.read_csv(price_csv)
        required = {"Interval Start", "Location", "LMP"}
        missing_columns = required - set(prices.columns)
        if missing_columns:
            raise ValueError(
                f"Price CSV is missing required columns: {sorted(missing_columns)}"
            )
        prices["Interval Start"] = (
            pd.to_datetime(prices["Interval Start"], utc=True)
            .dt.tz_convert(TZ)
        )
        prices["LMP"] = pd.to_numeric(prices["LMP"], errors="coerce")
        if price_location == "average":
            selected_locations = PRICE_LOCATIONS
        elif price_location in PRICE_LOCATIONS:
            selected_locations = (price_location,)
        else:
            raise ValueError(
                f"price_location must be 'average' or one of {PRICE_LOCATIONS}"
            )
        prices = prices[prices["Location"].isin(selected_locations)]
        if prices.duplicated(["Interval Start", "Location"]).any():
            raise ValueError("Price CSV has duplicate interval/location rows")

        by_hub = prices.pivot(
            index="Interval Start", columns="Location", values="LMP"
        )
        missing_hubs = set(selected_locations) - set(by_hub.columns)
        if missing_hubs:
            raise ValueError(
                f"Price CSV is missing hub(s): {sorted(missing_hubs)}"
            )
        by_hub = by_hub.loc[:, list(selected_locations)].sort_index()
        if by_hub.isna().any().any():
            raise ValueError(
                "Price CSV has missing or non-numeric LMPs for a selected hub"
            )

        selected_price = (
            by_hub.mean(axis=1) if price_location == "average"
            else by_hub[price_location]
        ).sort_index()
        if selected_price.index.has_duplicates:
            raise ValueError("Price CSV has duplicate timestamps")
        hourly_prices = selected_price.resample("1h").mean().rename("price")
        interval_counts = selected_price.resample("1h").count()
        if (interval_counts != 12).any():
            raise ValueError(
                "Price CSV has incomplete five-minute intervals within an hour"
            )
        series.append(hourly_prices)

    df = pd.concat(series, axis=1)
    missing_forecast = df["load"].notna() & df["fcst"].isna()
    if missing_forecast.any():
        raise ValueError(
            f"Day-ahead forecast is missing for "
            f"{int(missing_forecast.sum())} load hours"
        )
    if price_csv is not None:
        missing_price = df["load"].notna() & df["fcst"].notna() & df["price"].isna()
        if missing_price.any():
            raise ValueError(
                f"Price data is missing {int(missing_price.sum())} "
                "load/forecast hours"
            )
    df["ramp"] = (df["load"] - df["load"].shift(2)) / df["fcst"]   # true 2-h ramp
    required = ["load", "fcst", "ramp"]
    if price_csv is not None:
        required.append("price")
    df = df.dropna(subset=required)
    df["hour"] = df.index.hour
    df["resid"] = (df["load"] - df["fcst"]) / df["fcst"]           # observed r_t
    df["load_pct"] = df["load"].rank(pct=True)   # convenience only (not used for labels)
    # An optional validated real-time LMP file can be joined above as df["price"].
    return df


@dataclass
class RegimeThresholds:
    """Fit on TRAIN only, then reuse on test."""
    ramp_hi: float
    resid_ramp: float
    resid_hi: float
    load_hi: float


def fit_regime_thresholds(train: pd.DataFrame, ramp_q: float = 0.85,
                          resid_ramp_q: float = 0.75, resid_hi_q: float = 0.95,
                          load_q: float = 0.90) -> RegimeThresholds:
    return RegimeThresholds(
        ramp_hi=float(train["ramp"].quantile(ramp_q)),
        resid_ramp=float(train["resid"].quantile(resid_ramp_q)),
        resid_hi=float(train["resid"].quantile(resid_hi_q)),
        load_hi=float(train["load"].quantile(load_q)))


def label_regimes(df: pd.DataFrame, thr: RegimeThresholds | None = None) -> pd.Series:
    """Heuristic GUESSES, not inferred regimes (use to init / compare an HMM).
    HIGH_DEMAND: load above train load_hi AND residual above train resid_hi
    RAMP       : fast ramp OR residual above train resid_ramp
    NORMAL     : everything else
    If thr is None, thresholds are fit on df itself (leaks if df includes test)."""
    thr = thr or fit_regime_thresholds(df)
    z = pd.Series(int(Regime.NORMAL), index=df.index, dtype=int)
    z[(df["ramp"] > thr.ramp_hi) | (df["resid"] > thr.resid_ramp)] = int(Regime.RAMP)
    z[(df["load"] > thr.load_hi) & (df["resid"] > thr.resid_hi)] = int(Regime.HIGH_DEMAND)
    return z.rename("z")


def regime_counts(z: pd.Series, name: str = "") -> pd.Series:
    c = z.value_counts().reindex([0, 1, 2], fill_value=0)
    print(f"regime hours {name}: NORMAL={c[0]} RAMP={c[1]} HIGH_DEMAND={c[2]} "
          f"({100 * c[2] / max(len(z), 1):.1f}% high-demand)")
    return c


def check_coverage(df: pd.DataFrame) -> pd.Series:
    """Hours present per day (expect 24). Run before fitting anything."""
    c = df.groupby(df.index.date).size()
    print(f"range {df.index.min()} -> {df.index.max()}; "
          f"days={len(c)}; incomplete days={(c < 24).sum()}")
    return c


# ----------------------------------------------------------------------------
# 4. Emission + transition model, belief update
# ----------------------------------------------------------------------------
def fit_emissions(df: pd.DataFrame, z: pd.Series) -> pd.DataFrame:
    """Per-regime Gaussian on residual (+ lognormal price if available)."""
    g = df.assign(z=z).groupby("z")
    out = g["resid"].agg(["mean", "std", "count"]).reindex([0, 1, 2])
    out["std"] = out["std"].fillna(out["std"].mean()).fillna(0.01)
    out["mean"] = out["mean"].fillna(0.0)
    if "price" in df:
        lp = np.log(df["price"].clip(lower=1))
        gl = lp.groupby(z)
        out["log_price_mu"] = gl.mean().reindex([0, 1, 2])
        out["log_price_sd"] = gl.std().reindex([0, 1, 2]).fillna(1.0)
    return out


def fit_transitions(z: pd.Series, bins=((0, 6), (6, 12), (12, 18), (18, 24))):
    """Time-of-day-dependent Markov chain T[bin][z, z'] by counting.
    Only counts pairs exactly 1 hour apart."""
    gap = z.index.to_series().diff().shift(-1) == pd.Timedelta("1h")
    zz = pd.DataFrame({"z": z, "zn": z.shift(-1), "h": z.index.hour})[gap.values].dropna()
    T = {}
    for lo, hi in bins:
        sub = zz[(zz.h >= lo) & (zz.h < hi)]
        C = np.ones((3, 3))                                   # Laplace smoothing
        for a, b in zip(sub.z.astype(int), sub.zn.astype(int)):
            C[a, b] += 1
        T[(lo, hi)] = C / C.sum(1, keepdims=True)
    return T


def belief_update(b: np.ndarray, T: np.ndarray, emis: pd.DataFrame,
                  r: float, y: int | None, eps: float,
                  price: float | None = None) -> np.ndarray:
    """Bayes filter: b'(z') ∝ P(o|z') * sum_z T[z,z'] b(z)"""
    from scipy.stats import norm
    pred = b @ T
    lik = norm.pdf(r, emis["mean"].values, emis["std"].values + 1e-9)
    if price is not None and "log_price_mu" in emis:
        lik = lik * norm.pdf(np.log(max(price, 1.0)),
                             emis["log_price_mu"].values,
                             emis["log_price_sd"].values + 1e-9)
    if y is not None:                                         # alert likelihood
        lik = lik * np.where(np.arange(3) == y, 1 - eps, eps / 2)
    post = pred * lik
    s = post.sum()
    return post / s if s > 0 else pred


# ----------------------------------------------------------------------------
if __name__ == "__main__":
    rng = np.random.default_rng(0)
    days = 40
    idx = pd.date_range("2025-11-01", periods=24 * days * 12, freq="5min", tz="UTC")
    h = idx.hour + idx.minute / 60
    shape = lambda h: 22000 + 4000 * np.sin((h - 9) / 24 * 2 * np.pi)
    load = shape(h) + rng.normal(0, 300, len(idx))
    pd.DataFrame({"Interval Start": idx.astype(str), "Load": load}).to_csv("/tmp/l.csv", index=False)
    hi = pd.date_range("2025-11-01", periods=24 * days, freq="1h", tz="UTC")
    pd.DataFrame({"Interval Start": hi.astype(str),
                  "Publish Time": (hi - pd.Timedelta("36h")).astype(str),
                  "Load Forecast": shape(hi.hour)}).to_csv("/tmp/f.csv", index=False)
    df = build_hourly("/tmp/l.csv", "/tmp/f.csv")
    check_coverage(df)
    cut = int(len(df) * 0.75)
    thr = fit_regime_thresholds(df.iloc[:cut])
    z = label_regimes(df, thr)
    regime_counts(z.iloc[:cut], "train"); regime_counts(z.iloc[cut:], "test")
    print(fit_emissions(df, z))
    T = fit_transitions(z)
    P = Params()
    s = State(3, Regime.HIGH_DEMAND, 18, 2)
    print(reward(s, Action(Batt.DISCHARGE, 1), 1.0, 300.0, P))
    print(reward(s, Action(Batt.CHARGE, 0), 1.0, 300.0, P))
    print(next_state(s, Action(Batt.DISCHARGE, 1), T, rng))
