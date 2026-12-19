"""Loading of the two public datasets used in the demo.

Marine: UCI "Condition Based Maintenance of Naval Propulsion Plants"
        (Coraddu et al., 2014) - numerical simulator of a CODLAG frigate
        gas-turbine propulsion plant, 11 934 steady-state points.
Energy: Open Power System Data, time_series 2020-10-06 - hourly Finnish load,
        ENTSO-E day-ahead load forecast and onshore wind generation 2015-2020.
"""
from __future__ import annotations

import hashlib
import io
import tempfile
import zipfile
from pathlib import Path

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
ARTIFACTS = ROOT / "artifacts"

UCI_URL = "https://archive.ics.uci.edu/static/public/316/condition+based+maintenance+of+naval+propulsion+plants.zip"
OPSD_URL = "https://data.open-power-system-data.org/time_series/2020-10-06/time_series_60min_singleindex.csv"

# SHA-256 of the UCI data file the committed artifacts were built from. A
# mismatch means the download changed or was corrupted, so the pipeline stops
# rather than silently producing different numbers.
UCI_DATA_SHA256 = "de0ea69da1efaab8b9655ffed828547d10dd68c1fb8c6e0163e6a988def393a6"
# (connect, read) timeouts in seconds; the OPSD file is about 130 MB.
_TIMEOUT = (15, 300)

MARINE_COLS = ["lp", "v", "GTT", "GTn", "GGn", "Ts", "Tp", "T48", "T1", "T2", "P48", "P1", "P2", "Pexh", "TIC", "mf", "kMc", "kMt"]
# T1 and P1 are constant in the dataset; lp is a 1:1 function of v.
MARINE_SENSORS = ["GTT", "GTn", "GGn", "Ts", "Tp", "T48", "T2", "P48", "P2", "Pexh", "TIC", "mf"]
MARINE_FEATURES = ["v"] + MARINE_SENSORS
MARINE_TARGETS = ["kMc", "kMt"]
SENSOR_LABELS = {
    "v": "Ship speed [kn]", "GTT": "GT shaft torque [kN m]", "GTn": "GT speed [rpm]",
    "GGn": "Gas generator speed [rpm]", "Ts": "Stbd propeller torque [kN]", "Tp": "Port propeller torque [kN]",
    "T48": "HP turbine exit temp [C]", "T2": "Compressor outlet temp [C]", "P48": "HP turbine exit pressure [bar]",
    "P2": "Compressor outlet pressure [bar]", "Pexh": "Exhaust pressure [bar]", "TIC": "Turbine injection control [%]",
    "mf": "Fuel flow [kg/s]", "kMc": "Compressor decay coefficient", "kMt": "Turbine decay coefficient",
}


def _session() -> requests.Session:
    """HTTP session that retries transient failures with backoff."""
    retry = Retry(total=4, backoff_factor=2,
                  status_forcelist=(429, 500, 502, 503, 504),
                  allowed_methods=("GET",))
    s = requests.Session()
    s.mount("https://", HTTPAdapter(max_retries=retry))
    return s


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_marine() -> pd.DataFrame:
    path = RAW / "UCI CBM Dataset" / "data.txt"
    if not path.exists():
        RAW.mkdir(parents=True, exist_ok=True)
        with _session() as s:
            r = s.get(UCI_URL, timeout=_TIMEOUT)
            r.raise_for_status()
        zipfile.ZipFile(io.BytesIO(r.content)).extractall(RAW)
        got = _sha256(path)
        if got != UCI_DATA_SHA256:
            path.unlink()
            raise RuntimeError(
                f"UCI data file checksum mismatch ({got}); expected "
                f"{UCI_DATA_SHA256}. Download it again or check the source."
            )
    df = pd.read_csv(path, sep=r"\s+", header=None, names=MARINE_COLS)
    df["kMc"] = df["kMc"].round(3)
    df["kMt"] = df["kMt"].round(3)
    return df


def load_energy() -> pd.DataFrame:
    """Hourly Finnish load / day-ahead load forecast / wind [MW], UTC index."""
    small = RAW / "opsd_fi.csv"
    if not small.exists():
        RAW.mkdir(parents=True, exist_ok=True)
        with _session() as s, tempfile.TemporaryFile() as tmp:
            with s.get(OPSD_URL, timeout=_TIMEOUT, stream=True) as r:
                r.raise_for_status()
                for chunk in r.iter_content(1 << 20):
                    tmp.write(chunk)
            tmp.seek(0)
            df = pd.read_csv(tmp, usecols=lambda c: c == "utc_timestamp" or c.startswith("FI_"))
        df = df.dropna(subset=["FI_load_actual_entsoe_transparency"])
        if len(df) < 40_000:  # 2015-2020 hourly is about 50,000 rows
            raise RuntimeError(f"OPSD download looks truncated ({len(df)} rows).")
        df.to_csv(small, index=False)
    df = pd.read_csv(small, parse_dates=["utc_timestamp"]).set_index("utc_timestamp").sort_index()
    df = df.rename(columns={
        "FI_load_actual_entsoe_transparency": "load",
        "FI_load_forecast_entsoe_transparency": "load_da_forecast",
        "FI_wind_onshore_generation_actual": "wind",
    })
    df = df.asfreq("h")
    df["load_da_forecast"] = df["load_da_forecast"].ffill(limit=3)
    return df
