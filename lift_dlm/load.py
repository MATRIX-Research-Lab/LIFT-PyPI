"""Step 1 — Data Loading.

Functions
---------
simulate     : Generate synthetic patient-day data at any scale
from_csv     : Load patient-day CSV into a DataFrame
from_parquet : Stream a single state from a partitioned Parquet directory
to_parquet   : One-time conversion of a CSV to Hive-partitioned Parquet
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd


# ── Public API ────────────────────────────────────────────────────────────────

def simulate(
    n_rows: int = 10_000,
    out_file: Optional[str] = None,
    states: List[str] = ("CA", "FL", "IL"),
    n_facilities_per_state: int = 10,
    seed: int = 42,
    verbose: bool = True,
) -> pd.DataFrame:
    """Generate synthetic patient-day data.

    The data contain a continuous exposure (``pm25``) and a binary
    time-varying modifier (``ehe``), the defaults used by
    :func:`lift_dlm.process.aggregate`.

    Parameters
    ----------
    n_rows : int
        Approximate number of rows to generate (default 10,000).
    out_file : str, optional
        If given, write the result to this CSV path.
    states : list of str
        States to include (default CA, FL, IL).
    n_facilities_per_state : int
        Facilities per state (default 10).
    seed : int
        Random seed (default 42).
    verbose : bool
        Print progress (default True).

    Returns
    -------
    pd.DataFrame
        Patient-day data with columns: state, patient_id, match_id,
        facility_id, date, outcome, pm25, ehe, age, male, race,
        hispanic, comorbid_Diabetes.
    """
    rng = np.random.default_rng(seed)
    states = list(states)
    n_ref = 3
    rows_per_patient = 1 + n_ref
    n_patients_per_state = max(1, n_rows // (len(states) * rows_per_patient))
    dates_pool = pd.date_range("2010-01-01", "2019-12-31", freq="D")

    if verbose:
        total = len(states) * n_patients_per_state * rows_per_patient
        print(f"[Load] Simulating ~{total:,} rows across {len(states)} states...")

    t0 = time.time()
    records = []
    for s in states:
        facs = [f"FAC_{s}_{i:03d}" for i in range(1, n_facilities_per_state + 1)]
        for p in range(1, n_patients_per_state + 1):
            pid      = f"PAT_{s}_{p:04d}"
            match_id = states.index(s) * n_patients_per_state + p
            fac      = str(rng.choice(facs))
            case_d   = pd.Timestamp(rng.choice(dates_pool))
            offsets  = rng.choice([d for d in range(-21, 22) if d != 0],
                                  size=n_ref, replace=False)
            all_dates = [case_d] + [case_d + pd.Timedelta(days=int(o))
                                    for o in offsets]
            pm25_base = float(rng.uniform(5, 35))
            ehe_base  = int(rng.integers(0, 2))

            for di, (dt, oc) in enumerate(zip(all_dates, [1] + [0] * n_ref)):
                records.append({
                    "state":             s,
                    "patient_id":        pid,
                    "match_id":          match_id,
                    "facility_id":       fac,
                    "date":              dt.date(),
                    "outcome":           oc,
                    "pm25":              round(max(0.0, pm25_base + float(rng.normal(0, 3))), 2),
                    "ehe":               int(rng.random() < (0.1 + 0.1 * ehe_base)),
                    "age":               int(rng.uniform(40, 85)),
                    "male":              int(rng.random() < 0.55),
                    "race":              int(rng.integers(1, 5)),
                    "hispanic":          int(rng.random() < 0.15),
                    "comorbid_Diabetes": int(rng.random() < 0.4),
                })

    df = pd.DataFrame(records)

    if out_file:
        df.to_csv(out_file, index=False)
        if verbose:
            print(f"[Load] Written to {out_file}")

    if verbose:
        print(f"[Load] {len(df):,} rows simulated in {time.time()-t0:.2f}s")

    return df


def from_csv(path: str, state: Optional[str] = None) -> pd.DataFrame:
    """Load patient-day data from a CSV file.

    Parameters
    ----------
    path : str
        Path to the CSV file.
    state : str, optional
        If given, filter to this state only.

    Returns
    -------
    pd.DataFrame
    """
    df = pd.read_csv(path, parse_dates=["date"])
    if state is not None:
        df = df[df["state"] == state].reset_index(drop=True)
    return df


def from_parquet(parquet_dir: str, state: str) -> pd.DataFrame:
    """Load a single state's patient-day data from a partitioned Parquet directory.

    Uses DuckDB for fast predicate-pushdown reads — never loads other states.

    Parameters
    ----------
    parquet_dir : str
        Root of the Hive-partitioned Parquet directory.
    state : str
        State to load (e.g. ``"TX"``).

    Returns
    -------
    pd.DataFrame
    """
    import duckdb
    pattern = str(Path(parquet_dir) / f"state={state}" / "*.parquet")
    return duckdb.query(f"SELECT * FROM read_parquet('{pattern}')").df()


def to_parquet(
    csv_path: str,
    parquet_dir: str,
    partition_var: str = "state",
    compression: str = "snappy",
    verbose: bool = True,
) -> None:
    """Convert a patient-day CSV to Hive-partitioned Parquet (run once).

    Streams the CSV through PyArrow — never loads the full file into RAM.
    Output is partitioned by ``partition_var`` (default ``"state"``),
    producing one subdirectory per state.

    Parameters
    ----------
    csv_path : str
        Input CSV file path.
    parquet_dir : str
        Output directory (created if needed).
    partition_var : str
        Column to partition by (default ``"state"``).
    compression : str
        Parquet compression codec (default ``"snappy"``).
    verbose : bool
        Print progress (default True).
    """
    import pyarrow.csv as pa_csv
    import pyarrow.dataset as ds

    if verbose:
        print(f"[Load] Converting {csv_path} → {parquet_dir} ...")

    t0 = time.time()
    table = pa_csv.read_csv(csv_path)
    ds.write_dataset(
        table,
        base_dir=parquet_dir,
        format="parquet",
        partitioning=ds.partitioning(
            pa_schema=table.schema.field(partition_var),
            flavor="hive",
        ),
        existing_data_behavior="overwrite_or_ignore",
        file_options=ds.ParquetFileFormat().make_write_options(compression=compression),
    )

    if verbose:
        print(f"[Load] Done in {time.time()-t0:.1f}s → {parquet_dir}")
