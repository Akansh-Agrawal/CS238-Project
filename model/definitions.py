"""
POMDP definitions for "Watt Comes Next?" (CS238 project).
State s=(x, z, tau, k), action a=(u, q), obs o=(r, price, y), reward R.
Also: how to turn your CAISO-style Load (5-min) + Load Forecast (hourly) CSVs
into the observed residual r_t and heuristic regime labels (to init the HMM).
"""
from dataclasses import dataclass
from enum import IntEnum
import numpy as np
import pandas as pd


# ----------------------------------------------------------------------------
# 1. State / action / observation
# ----------------------------------------------------------------------------
class Regime(IntEnum):          # hidden z_t
    # HIGH_DEMAND is provisional: load/forecast alone cannot prove a supply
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
    x: int          # battery SoC level, 0..N_LEVELS-1 (observed)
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
    batt_step_mwh: float = 1.0      # energy per level (scaled units)
    p_max_mw: float = 1.0           # max charge/discharge per hour (1 level)
    eta: float = 0.92               # one-way efficiency
    k0: int = 3                     # alerts per day
    kappa: float = 5.0              # alert cost
    lam: float = 500.0              # $/MWh of unserved energy (VoLL-like)
    eps: float = 0.1                # alert error prob
    # purchase cap per regime as fraction of baseline load (scarcity binds)
    # PLACEHOLDERS: scale battery/cap/penalties to the system you model
    cap_frac = {Regime.NORMAL: 10.0, Regime.RAMP: 1.3, Regime.HIGH_DEMAND: 0.9}


def battery_step(x: int, u: Batt, p: Params):
    """Returns (x_next, grid_delta_mwh). grid_delta>0 = extra draw from grid
    (charging), <0 = energy supplied to load (discharging)."""
    if u == Batt.CHARGE and x < p.n_levels - 1:
        return x + 1, p.batt_step_mwh / p.eta
    if u == Batt.DISCHARGE and x > 0:
        return x - 1, -p.batt_step_mwh * p.eta
    return x, 0.0                    # hold, or action blocked by limits


def reward(s: State, a: Action, load_mwh: float, price: float,
           p: Params) -> tuple[float, dict]:
    """R = -(rho_t * m_t + lam * U_t + kappa * q_t)"""
    if a.q and s.k <= 0:
        raise ValueError("alert not allowed with k=0")
    x_next, delta = battery_step(s.x, a.u, p)
    need = max(0.0, load_mwh + delta)                 # energy to buy
    cap = p.cap_frac[s.z] * load_mwh                  # market cap in this regime
    m = min(need, cap)                                # purchased
    U = need - m                                      # unserved energy
    r = -(price * m + p.lam * U + p.kappa * a.q)
    return r, dict(m=m, U=U, x_next=x_next, k_next=s.k - a.q)


# ----------------------------------------------------------------------------
# 3. Data -> hourly residual -> regime labels
# ----------------------------------------------------------------------------
def build_hourly(load_csv: str, fcst_csv: str) -> pd.DataFrame:
    load = pd.read_csv(load_csv)
    fc = pd.read_csv(fcst_csv)
    for d, cols in ((load, ["Interval Start"]), (fc, ["Interval Start", "Publish Time"])):
        for c in cols:   # utc=True handles the -07:00/-08:00 DST switch
            d[c] = pd.to_datetime(d[c], utc=True)
            try:
                d[c] = d[c].dt.tz_convert("America/Los_Angeles")  # local hour-of-day
            except Exception:
                pass
    # 5-min load -> hourly mean (aligned with hourly forecast intervals)
    hl = (load.set_index("Interval Start")["Load"]
              .resample("1h").mean().rename("load"))
    # keep latest published forecast per hour
    fc = (fc.sort_values("Publish Time")
            .drop_duplicates("Interval Start", keep="last")
            .set_index("Interval Start")["Load Forecast"].rename("fcst"))
    df = pd.concat([hl, fc], axis=1).dropna()
    df["hour"] = df.index.hour
    df["resid"] = (df["load"] - df["fcst"]) / df["fcst"]       # observed r_t
    df["ramp"] = df["load"].diff(2) / df["fcst"]               # 2-h load ramp
    df["load_pct"] = df["load"].rank(pct=True)                 # level vs history
    # price: join gridstatus real-time price here as df["price"]
    return df


def label_regimes(df: pd.DataFrame,
                  resid_hi: float = 0.03,
                  scarcity_pct: float = 0.95) -> pd.Series:
    """Heuristic GUESSES, not inferred regimes. Use to initialize/compare an
    unsupervised HMM, not as ground truth. Thresholds are unverified.
    HIGH_DEMAND: load in top 5% of history AND under-forecast (resid > resid_hi)
    RAMP    : load rising fast (ramp in top 15%) or moderately under-forecast
    NORMAL  : everything else
    """
    ramp_thr = df["ramp"].quantile(0.85)
    z = pd.Series(Regime.NORMAL, index=df.index, dtype=int)
    z[(df["ramp"] > ramp_thr) | (df["resid"] > resid_hi / 2)] = Regime.RAMP
    z[(df["load_pct"] > scarcity_pct) & (df["resid"] > resid_hi)] = Regime.HIGH_DEMAND
    return z.rename("z")


# ----------------------------------------------------------------------------
def check_coverage(df: pd.DataFrame) -> pd.Series:
    """Hours present per day (expect 24). Run before fitting anything."""
    c = df.groupby(df.index.date).size()
    print(f"range {df.index.min()} -> {df.index.max()}; "
          f"days={len(c)}; incomplete days={(c < 24).sum()}")
    return c


# 4. What the regimes should look like (emission + transition model)
# ----------------------------------------------------------------------------
def fit_emissions(df: pd.DataFrame, z: pd.Series) -> pd.DataFrame:
    """Per-regime Gaussian on residual (+ lognormal price if available)."""
    g = df.assign(z=z).groupby("z")
    out = g["resid"].agg(["mean", "std", "count"])
    if "price" in df:
        out["log_price_mu"] = g["price"].apply(lambda p: np.log(p.clip(lower=1)).mean())
        out["log_price_sd"] = g["price"].apply(lambda p: np.log(p.clip(lower=1)).std())
    return out


def fit_transitions(z: pd.Series, bins=((0, 6), (6, 12), (12, 18), (18, 24))):
    """Time-of-day-dependent Markov chain T[bin][z, z'] by counting."""
    zz = pd.DataFrame({"z": z, "zn": z.shift(-1), "h": z.index.hour}).dropna()
    T = {}
    for lo, hi in bins:
        sub = zz[(zz.h >= lo) & (zz.h < hi)]
        C = np.ones((3, 3))                                   # Laplace smoothing
        for a, b in zip(sub.z.astype(int), sub.zn.astype(int)):
            C[a, b] += 1
        T[(lo, hi)] = C / C.sum(1, keepdims=True)
    return T


def belief_update(b: np.ndarray, T: np.ndarray, emis: pd.DataFrame,
                  r: float, y: int | None, eps: float) -> np.ndarray:
    """Bayes filter: b'(z') ∝ P(o|z') * sum_z T[z,z'] b(z)"""
    from scipy.stats import norm
    pred = b @ T
    lik = norm.pdf(r, emis["mean"].values, emis["std"].values + 1e-9)
    if y is not None:                                         # alert likelihood
        lik = lik * np.where(np.arange(3) == y, 1 - eps, eps / 2)
    post = pred * lik
    return post / post.sum()


# ----------------------------------------------------------------------------
if __name__ == "__main__":
    # smoke test on synthetic data shaped like your CSVs
    idx = pd.date_range("2025-11-01", periods=24 * 5 * 12, freq="5min", tz="UTC")
    h = idx.hour + idx.minute / 60
    shape = lambda h: 22000 + 4000 * np.sin((h - 9) / 24 * 2 * np.pi)
    load = shape(h) + np.random.default_rng(0).normal(0, 300, len(idx))
    pd.DataFrame({"Interval Start": idx.astype(str), "Load": load}).to_csv("/tmp/l.csv", index=False)
    hi = pd.date_range("2025-11-01", periods=24 * 5, freq="1h", tz="UTC")
    pd.DataFrame({"Interval Start": hi.astype(str), "Publish Time": (hi - pd.Timedelta("15h")).astype(str),
                  "Load Forecast": shape(hi.hour)}).to_csv("/tmp/f.csv", index=False)
    df = build_hourly("/tmp/l.csv", "/tmp/f.csv")
    check_coverage(df)
    z = label_regimes(df)
    print(fit_emissions(df, z))
    P = Params()
    print(reward(State(3, Regime.HIGH_DEMAND, 18, 2), Action(Batt.DISCHARGE, 1), 1.0, 300.0, P))