"""Download public CAISO load, DAM forecasts, and the three RTM trading hubs."""
from __future__ import annotations

import argparse
import io
from pathlib import Path
import subprocess
import time
from urllib.parse import urlencode
from zipfile import ZipFile

import numpy as np
import pandas as pd


TZ = "America/Los_Angeles"
HUBS = ("TH_NP15_GEN-APND", "TH_SP15_GEN-APND", "TH_ZP26_GEN-APND")
OASIS = "https://oasis.caiso.com/oasisapi/SingleZip"
OUTLOOK = "https://www.caiso.com/outlook/history"


def download(url):
    return subprocess.run(["curl", "-fsSL", "--retry", "3", "--max-time", "40", url],
                          check=True, capture_output=True).stdout


def oasis(start, end, query, market, version, **options):
    params = dict(queryname=query, market_run_id=market, version=version, resultformat=6,
                  startdatetime=start.tz_convert("UTC").strftime("%Y%m%dT%H:%M-0000"),
                  enddatetime=end.tz_convert("UTC").strftime("%Y%m%dT%H:%M-0000"), **options)
    with ZipFile(io.BytesIO(download(f"{OASIS}?{urlencode(params)}"))) as archive:
        files = [name for name in archive.namelist() if name.endswith(".csv")]
        if not files:
            raise ValueError(f"OASIS returned no CSV for {query} on {start.date()}")
        return pd.concat([pd.read_csv(archive.open(name)) for name in files], ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="2026-11-02")
    parser.add_argument("--end", default="2026-11-29", help="Exclusive local date")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    start, end = (pd.Timestamp(value, tz=TZ) for value in (args.start, args.end))
    days = pd.date_range(start, end, freq="D", inclusive="left")
    if not 1 <= len(days) <= 30:
        parser.error("provide one to 30 days")
    args.out.mkdir(parents=True, exist_ok=True)

    dam = oasis(start, end, "SLD_FCST", "DAM", 1)
    forecast = dam[dam.TAC_AREA_NAME == "CA ISO-TAC"]
    delivery = pd.to_datetime(forecast.INTERVALSTARTTIME_GMT, utc=True).dt.tz_convert(TZ)
    # Use the same prior-day 09:10 Pacific availability convention as GridStatus.
    published = (delivery.dt.tz_localize(None).dt.normalize() - pd.Timedelta(days=1)
                 + pd.Timedelta(hours=9, minutes=10)).dt.tz_localize(TZ)
    result = pd.DataFrame({"Interval Start": delivery, "Publish Time": published,
                           "Load Forecast": forecast.MW})
    expected_hours = pd.date_range(start, end, freq="h", inclusive="left")
    if result["Interval Start"].duplicated().any() or not pd.DatetimeIndex(result["Interval Start"].sort_values()).equals(expected_hours):
        raise ValueError("DAM forecast does not cover each requested hour exactly once")
    result.sort_values("Interval Start").to_csv(args.out / "forecast.csv", index=False)

    load_parts, lmp_parts = [], []
    for day in days:
        tomorrow = day + pd.DateOffset(days=1)
        expected = pd.date_range(day, tomorrow, freq="5min", inclusive="left")
        load = pd.read_csv(io.BytesIO(download(f"{OUTLOOK}/{day:%Y%m%d}/demand.csv")))
        usable = load.dropna(subset=["Current demand"])
        # The archived file may append the following midnight after a full day.
        if len(usable) == len(expected) + 1 and usable.Time.iloc[-1] == "00:00":
            usable = usable.iloc[:-1]
        if not np.array_equal(usable.Time, expected.strftime("%H:%M")):
            raise ValueError(f"5-minute demand time mismatch on {day.date()}")
        load_parts.append(pd.DataFrame({"Interval Start": expected, "Load": usable["Current demand"].to_numpy()}))
        time.sleep(4)
        rtm = oasis(day, tomorrow, "PRC_INTVL_LMP", "RTM", 3, node=",".join(HUBS))
        prices = rtm.loc[rtm.LMP_TYPE == "LMP", ["INTERVALSTARTTIME_GMT", "NODE", "VALUE"]].copy()
        prices.columns = ["Interval Start", "Location", "LMP"]
        prices["Interval Start"] = pd.to_datetime(prices["Interval Start"], utc=True).dt.tz_convert(TZ)
        target_index = pd.MultiIndex.from_product([expected, sorted(HUBS)], names=["Interval Start", "Location"])
        if not prices.set_index(["Interval Start", "Location"]).sort_index().index.equals(target_index):
            raise ValueError(f"RTM LMP data do not cover the requested hubs and intervals on {day.date()}")
        lmp_parts.append(prices)
        print(f"Validated {day.date()}", flush=True)
    pd.concat(load_parts, ignore_index=True).to_csv(args.out / "load.csv", index=False)
    pd.concat(lmp_parts, ignore_index=True).sort_values(["Interval Start", "Location"]).to_csv(args.out / "lmp.csv", index=False)


if __name__ == "__main__":
    main()
