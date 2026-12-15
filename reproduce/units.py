"""Experiment 4: units of the knots.  One natural spline, quintic and cubic, on the whole
of each public time series with the time as stored; RME of the values of SciPy, B-spline + IR, KD, KD+IR on the
native time axis and of SciPy after shifting and scaling the time to unit median spacing, against the exact spline
at 201 equally spaced points.  The series are downloaded once from their public sources into data/ (not part of the
repository; the licences of the sources differ).  Needs pandas and pyulog (PX4 log).
usage: python units.py          -> results/units_quintic.json, results/units_cubic.json"""
import json
import time
import urllib.request

import numpy as np

from common import DATA, METHODS, N_EVAL, RESULTS, fit, reference, rme, write_json

URLS = {
    "fred_dgs10.csv": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS10",
    "openmeteo_bielefeld_2024-01.json": ("https://archive-api.open-meteo.com/v1/archive?latitude=52.02&longitude=8.53"
                                         "&start_date=2024-01-01&end_date=2024-01-31&hourly=temperature_2m"
                                         "&timeformat=unixtime"),
    "binance_btcusdt_1h_2024-01.json": ("https://api.binance.com/api/v3/klines?symbol=BTCUSDT&interval=1h"
                                        "&startTime=1704067200000&limit=600"),
    "euroc_MH01_GT.txt": ("https://raw.githubusercontent.com/UZ-SLAMLab/ORB_SLAM3/master/evaluation/Ground_truth/"
                          "EuRoC_left_cam/MH01_GT.txt"),
    "px4_60f0a65f.ulg": "https://logs.px4.io/download?log=60f0a65f-fea3-46cc-b8db-23ac20adb24c",
}
SPLINES = {"quintic": (5, [(3, 0.0), (4, 0.0)]), "cubic": (3, [(2, 0.0)])}     # natural BC


def fetch(name):
    path = DATA / name
    if not path.exists():
        DATA.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(URLS[name], headers={"User-Agent": "Mozilla/5.0"})
        path.write_bytes(urllib.request.urlopen(req, timeout=300).read())
    return path


def series():
    """name -> (time as stored, as float64; values; unit)."""
    import pandas as pd
    from pyulog import ULog
    out = {}
    f = pd.read_csv(fetch("fred_dgs10.csv"))
    f = f[(f["observation_date"] >= "2023-01-01") & (f["observation_date"] < "2025-01-01")]
    f = f[pd.to_numeric(f["DGS10"], errors="coerce").notna()]
    dates, v = pd.to_datetime(f["observation_date"]), f["DGS10"].astype(float).to_numpy()
    out["FRED 10-y yield, daily"] = (dates.astype("int64").to_numpy().astype(float), v, "ns (pandas)")
    out["FRED 10-y yield, daily "] = ((dates.astype("int64") // 10 ** 9).to_numpy().astype(float), v, "s (Unix)")
    j = json.loads(fetch("openmeteo_bielefeld_2024-01.json").read_text())["hourly"]
    out["Open-Meteo temperature, hourly"] = (np.array(j["time"], float), np.array(j["temperature_2m"], float), "s (Unix)")
    k = json.loads(fetch("binance_btcusdt_1h_2024-01.json").read_text())
    out["Binance BTC/USDT close, hourly"] = (np.array([r[0] for r in k], float), np.array([float(r[4]) for r in k]),
                                             "ms (Unix)")
    e = np.loadtxt(fetch("euroc_MH01_GT.txt"), delimiter=",", comments="#")
    out["EuRoC MH01 position x, 20 Hz"] = (e[:, 0], e[:, 1], "ns")
    u = ULog(str(fetch("px4_60f0a65f.ulg")))
    lp = u.get_dataset("vehicle_local_position").data
    out["PX4 quadrotor altitude, 10 Hz"] = (lp["timestamp"].astype(float), -lp["z"].astype(float), "us (since boot)")
    gp = u.get_dataset("vehicle_global_position").data
    out["PX4 quadrotor altitude (GNSS), 5 Hz"] = (gp["timestamp"].astype(float), gp["alt"].astype(float), "us (since boot)")
    return out


def main():
    from scipy.interpolate import make_interp_spline
    S = series()
    for name, (d, nb) in SPLINES.items():
        out = []
        for sname, (x, y, unit) in S.items():
            ok = np.isfinite(y)
            x, y = x[ok], y[ok]
            assert np.all(np.diff(x) > 0)
            xq = np.linspace(x[0], x[-1], N_EVAL)
            t0 = time.time()
            ref = reference(x, y, d, nb, nb, xq, orders=[0], n_pert=0)["ref"][0]
            rec = dict(series=sname, unit=unit, n=len(x), h_median=float(np.median(np.diff(x))), t_ref=time.time() - t0)
            for m in METHODS:
                try:
                    rec[m] = rme(fit(m, x, y, d, nb, nb)(xq, 0), ref)
                except Exception:                                    # noqa: BLE001
                    rec[m] = float("inf")
            sc = float(np.median(np.diff(x)))
            rec["scipy_rescaled"] = rme(make_interp_spline((x - x[0]) / sc, y, k=d, bc_type=(nb, nb))((xq - x[0]) / sc), ref)
            out.append(rec)
            print(f"{name:8s} {sname:38s} {unit:16s} n={len(x):5d}  " +
                  "  ".join(f"{m} {rec[m]:.0e}" for m in METHODS + ["scipy_rescaled"]), flush=True)
        write_json(RESULTS / f"units_{name}.json", out)


if __name__ == "__main__":
    main()
