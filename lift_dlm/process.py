"""Step 2 — Structural Processing.

Functions
---------
aggregate : Patient-day → facility-day aggregation (DuckDB or memory backend)
validate  : Schema and integrity checks on patient-day data
"""

from __future__ import annotations

import time
from typing import Optional

import numpy as np
import pandas as pd


# ── Public API ────────────────────────────────────────────────────────────────

def aggregate(
    data: Optional[pd.DataFrame] = None,
    parquet_dir: Optional[str] = None,
    state: Optional[str] = None,
    backend: str = "memory",
    n_lags: int = 8,
    facility_var: str = "facility_id",
    date_var: str = "date",
    outcome_var: str = "outcome",
    exposure_var: str = "pm25",
    modifier_var: str = "ehe",
    verbose: bool = True,
) -> pd.DataFrame:
    """Aggregate patient-day data to facility-day level.

    This is the structural processing step: collapses individual patient
    records into facility-day summaries (case counts + mean exposures)
    that the analysis model operates on.

    Parameters
    ----------
    data : pd.DataFrame, optional
        In-memory patient-day data. Required when ``backend="memory"``.
    parquet_dir : str, optional
        Parquet directory partitioned by state. Required when
        ``backend="duckdb"``.
    state : str, optional
        State to process (required for ``backend="duckdb"``).
    backend : str
        ``"memory"`` (default) or ``"duckdb"``.
    n_lags : int
        Number of lags — used to validate the resulting data (default 8).
    facility_var, date_var, outcome_var : str
        Column names in patient-day data.
    exposure_var : str
        Continuous exposure column (default ``"pm25"``).
    modifier_var : str
        Binary time-varying modifier column (default ``"ehe"``).
    verbose : bool
        Print progress (default True).

    Returns
    -------
    pd.DataFrame
        Facility-day data with columns: facility, date, n_cases, exposure, modifier.
    """
    if backend == "duckdb":
        return _aggregate_duckdb(parquet_dir, state, n_lags,
                                 facility_var, date_var, outcome_var,
                                 exposure_var, modifier_var, verbose)
    return _aggregate_memory(data, facility_var, date_var, outcome_var,
                             exposure_var, modifier_var, verbose)


def validate(
    data: pd.DataFrame,
    required_cols: Optional[list] = None,
    exposure_var: str = "pm25",
    modifier_var: str = "ehe",
    verbose: bool = True,
) -> bool:
    """Validate patient-day data schema and integrity.

    Parameters
    ----------
    data : pd.DataFrame
        Patient-day data to validate.
    required_cols : list, optional
        Column names that must be present. Defaults to the standard schema.
    exposure_var : str
        Continuous exposure column (default ``"pm25"``).
    modifier_var : str
        Binary modifier column (default ``"ehe"``).
    verbose : bool
        Print results (default True).

    Returns
    -------
    bool
        True if all checks pass.
    """
    if required_cols is None:
        required_cols = ["state", "patient_id", "facility_id", "date",
                         "outcome", exposure_var, modifier_var]

    errors = []
    for col in required_cols:
        if col not in data.columns:
            errors.append(f"Missing column: {col}")

    if "outcome" in data.columns:
        if not data["outcome"].isin([0, 1]).all():
            errors.append("outcome must be 0 or 1")

    if modifier_var in data.columns:
        if not data[modifier_var].isin([0, 1]).all():
            errors.append(f"{modifier_var} must be 0 or 1")

    if exposure_var in data.columns:
        if (data[exposure_var] < 0).any():
            errors.append(f"{exposure_var} contains negative values")

    if verbose:
        if errors:
            for e in errors:
                print(f"[Process] FAIL: {e}")
        else:
            print(f"[Process] Validation passed — {len(data):,} rows, "
                  f"{data.columns.tolist()}")

    return len(errors) == 0


# ── Backends ──────────────────────────────────────────────────────────────────

def _aggregate_memory(data, facility_var, date_var, outcome_var,
                      exposure_var, modifier_var, verbose):
    if verbose:
        print("[Process] Aggregating patient-day → facility-day (memory)...")
    t0 = time.time()

    df = data.copy()
    df[date_var] = pd.to_datetime(df[date_var])

    fac_day = (
        df.groupby([facility_var, date_var])
        .agg(
            n_cases=(outcome_var, "sum"),
            exposure=(exposure_var, "mean"),
            modifier=(modifier_var, "max"),
        )
        .reset_index()
        .rename(columns={facility_var: "facility", date_var: "date"})
    )

    if verbose:
        print(f"[Process] {len(fac_day):,} facility-days, "
              f"{int(fac_day['n_cases'].sum()):,} cases  "
              f"[{time.time()-t0:.2f}s]")

    return fac_day


def _aggregate_duckdb(parquet_dir, state, n_lags,
                      facility_var, date_var, outcome_var,
                      exposure_var, modifier_var, verbose):
    import duckdb
    from pathlib import Path

    if verbose:
        print(f"[Process] Aggregating state={state} via DuckDB...")
    t0 = time.time()

    pattern = str(Path(parquet_dir) / f"state={state}" / "*.parquet")

    # Build UNION ALL of lagged queries, one per lag
    lag_unions = "\nUNION ALL\n".join([
        f"""SELECT {facility_var} AS facility,
                   DATE_ADD(CAST({date_var} AS DATE), INTERVAL {l} DAY) AS date,
                   {outcome_var} AS n_cases,
                   {exposure_var} AS exposure,
                   {modifier_var} AS modifier,
                   {l} AS lag
            FROM read_parquet('{pattern}')"""
        for l in range(n_lags)
    ])

    sql = f"""
    SELECT facility, date,
           SUM(n_cases) AS n_cases,
           AVG(exposure) AS exposure,
           MAX(modifier) AS modifier
    FROM ({lag_unions})
    GROUP BY facility, date
    """

    fac_day = duckdb.query(sql).df()
    fac_day["date"] = pd.to_datetime(fac_day["date"])

    if verbose:
        print(f"[Process] {len(fac_day):,} facility-days  [{time.time()-t0:.2f}s]")

    return fac_day
