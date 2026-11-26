"""Readers for measured SKAB runs, full HAI 21.03 campaigns, and SWaT exports."""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd

CHANNELS = ["Accelerometer1RMS", "Accelerometer2RMS", "Current", "Pressure",
            "Temperature", "Thermocouple", "Voltage", "Volume Flow RateRMS"]


@dataclass
class Run:
    name: str
    time: np.ndarray
    x: np.ndarray
    y: np.ndarray


def read_skab(root):
    runs = []
    for path in sorted(Path(root).rglob("*.csv")):
        frame = pd.read_csv(path, sep=";")
        if not set(CHANNELS).issubset(frame):
            raise ValueError(f"Unrecognized input in SKAB folder: {path}")
        y = frame["anomaly"].to_numpy() if "anomaly" in frame else None
        if y is None and path.stem != "anomaly-free":
            raise ValueError(f"Missing anomaly labels in {path}")
        if y is None:
            y = np.zeros(len(frame))
        runs.append(make_run(path.relative_to(root).as_posix(), frame["datetime"],
                             frame[CHANNELS], y))
    if len(runs) < 5:
        raise ValueError("At least five time-stamped, independently recorded runs are needed.")
    runs.sort(key=lambda r: r.time[0])
    # Overlapping clock intervals would invalidate a strictly forward split.
    for first, second in zip(runs, runs[1:]):
        if first.time[-1] >= second.time[0]:
            raise ValueError(f"Overlapping run intervals: {first.name}, {second.name}")
    ntrain = max(2, int(len(runs) * 0.4))
    nval = max(1, int(len(runs) * 0.25))
    return CHANNELS, (runs[:ntrain], runs[ntrain:ntrain + nval], runs[ntrain + nval:])


def make_run(name, times, features, labels, dayfirst=False):
    times = pd.to_datetime(times, dayfirst=dayfirst, errors="raise", format="mixed")
    time = np.asarray(times, dtype="datetime64[ns]")
    values = features.apply(pd.to_numeric, errors="raise").to_numpy(dtype=np.float32)
    y = np.asarray(labels)
    if np.isnat(time).any() or np.any(np.diff(time) <= np.timedelta64(0, "ns")):
        raise ValueError(f"Missing, repeated or unordered times in {name}")
    if not np.isfinite(values).all() or not np.isin(y, [0, 1]).all():
        raise ValueError(f"Invalid features or labels in {name}")
    return Run(name, time, values, y.astype(np.int8))


def tabular(path, header):
    path = Path(path)
    if path.suffix.lower() in (".xlsx", ".xlsm"):
        f = pd.read_excel(path, header=header)
    else:
        f = pd.read_csv(path, sep=None, engine="python", header=header)
    f.columns = [str(c).strip() for c in f.columns]
    if not f.columns.is_unique:
        raise ValueError("Input contains repeated column names")
    return f


def read_swat(normal, attack, timecol, labelcol, header):
    a, b = tabular(normal, header), tabular(attack, header)
    if timecol not in a or timecol not in b or labelcol not in b:
        raise ValueError(f"Check --timecol, --labelcol and --header. Columns: {list(b)}")
    cols = [c for c in a if c not in (timecol, labelcol)]
    if set(cols) != set(b.columns) - {timecol, labelcol}:
        raise ValueError("Normal and attack file feature schemas differ")

    def labels(frame):
        raw = frame[labelcol].astype(str).str.casefold().str.replace(r"\s+", "", regex=True)
        y = raw.map({"normal": 0, "attack": 1, "0": 0, "1": 1, "0.0": 0, "1.0": 1})
        if y.isna().any():
            raise ValueError(f"Unknown SWaT labels: {raw[y.isna()].unique()}")
        return y.to_numpy()

    if labelcol in a and np.any(labels(a)):
        raise ValueError("The nominal training file contains labeled anomalies")
    pos = int(0.8 * len(a))

    def group(name, frame, y):
        f = frame[cols].replace(r"^\s*$", np.nan, regex=True).ffill()
        return make_run(name, frame[timecol], f, y, dayfirst=True)

    tr = group("SWaT normal train", a.iloc[:pos], np.zeros(pos))
    va = group("SWaT normal calibration", a.iloc[pos:], np.zeros(len(a) - pos))
    te = group("SWaT evaluation", b, labels(b))
    if not tr.time[-1] < va.time[0] <= va.time[-1] < te.time[0]:
        raise ValueError("SWaT train, calibration and evaluation periods overlap")
    return cols, ([tr], [va], [te])


def read_hai(data_dir=None, normal=None, attack=None, timecol="time", labelcol="attack"):
    """Load complete official HAI 21.03 suite (train1-3, test1-4) or explicit single normal/attack pair."""
    drop_cols = {timecol, labelcol, "attack_P1", "attack_P2", "attack_P3"}
    if normal is not None and attack is not None:
        a = pd.read_csv(normal)
        b = pd.read_csv(attack)
        a.columns = [str(c).strip() for c in a.columns]
        b.columns = [str(c).strip() for c in b.columns]
        cols = [c for c in a.columns if c not in drop_cols]
        if set(cols) != (set(b.columns) - drop_cols):
            raise ValueError("HAI normal and attack feature schemas differ")
        if labelcol in a and np.any(a[labelcol].to_numpy() != 0):
            raise ValueError("HAI nominal training file contains labeled anomalies")
        pos = int(0.8 * len(a))
        tr = make_run("HAI-train", a[timecol].iloc[:pos], a[cols].iloc[:pos], np.zeros(pos))
        va = make_run("HAI-cal", a[timecol].iloc[pos:], a[cols].iloc[pos:], np.zeros(len(a) - pos))
        te = make_run("HAI-test", b[timecol], b[cols], b[labelcol].to_numpy())
        return cols, ([tr], [va], [te])

    root = Path(data_dir)
    train_files = sorted(root.glob("train*.csv.gz"))
    test_files = sorted(root.glob("test*.csv.gz"))
    if not train_files or not test_files:
        raise FileNotFoundError(f"Expected train*.csv.gz and test*.csv.gz in {root}")
    cols = None
    tr_runs, va_runs, te_runs = [], [], []
    for p in train_files:
        df = pd.read_csv(p)
        df.columns = [str(c).strip() for c in df.columns]
        if cols is None:
            cols = [c for c in df.columns if c not in drop_cols]
        if labelcol in df and np.any(df[labelcol].to_numpy() != 0):
            raise ValueError(f"HAI training file {p.name} contains labeled anomalies")
        pos = int(0.8 * len(df))
        stem = p.name.replace(".csv.gz", "")
        tr_runs.append(make_run(f"HAI-{stem}-fit", df[timecol].iloc[:pos], df[cols].iloc[:pos], np.zeros(pos)))
        va_runs.append(make_run(f"HAI-{stem}-cal", df[timecol].iloc[pos:], df[cols].iloc[pos:], np.zeros(len(df) - pos)))
    for p in test_files:
        df = pd.read_csv(p)
        df.columns = [str(c).strip() for c in df.columns]
        if set(cols) != (set(df.columns) - drop_cols):
            raise ValueError(f"HAI schema mismatch in {p.name}")
        stem = p.name.replace(".csv.gz", "")
        te_runs.append(make_run(f"HAI-{stem}", df[timecol], df[cols], df[labelcol].to_numpy()))
    return cols, (tr_runs, va_runs, te_runs)


def windows(x, length):
    return np.lib.stride_tricks.sliding_window_view(x, length, axis=0).transpose(0, 2, 1)


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for part in iter(lambda: stream.read(1 << 20), b""):
            h.update(part)
    return h.hexdigest()
