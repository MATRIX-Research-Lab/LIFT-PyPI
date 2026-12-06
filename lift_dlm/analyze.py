"""Step 3 — Analysis (main function).

Functions
---------
run            : Full analysis on a single state's facility-day data
run_all_states : Loop over all states, write per-state results
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd
from scipy.linalg import solve
from scipy.stats import chi2, norm


# ══════════════════════════════════════════════════════════════════════════════
# PUBLIC API
# ══════════════════════════════════════════════════════════════════════════════

def run(
    facility_day: pd.DataFrame,
    facility_var: str = "facility",
    date_var: str = "date",
    case_var: str = "n_cases",
    exposure_var: str = "exposure",
    modifier_var: str = "modifier",
    n_lags: int = 8,
    spline_df: int = 3,
    run_cbp: bool = False,
    n_perm_cbp: int = 499,
    alpha: float = 0.05,
    verbose: bool = True,
) -> dict:
    """Main analysis function: fits the distributed-lag interaction model.

    Takes facility-day data (output of ``process.aggregate``), fits the
    diagonal interaction model using a fast Newton-Raphson conditional
    Poisson solver, computes cluster-robust sandwich standard errors, and
    returns the primary Cauchy(Sp) p-value.

    Model
    -----
    log E[Y|s] = α_s
        + Σ β_l · X_{f,t-l}
        + Σ δ_l · Z_{f,t-l}
        + Σ γ_l · X_{f,t-l} · Z_{f,t-l}

    X is the continuous exposure and Z the binary time-varying modifier.
    H₀: γ = 0 (no exposure-by-modifier interaction at any lag).

    Parameters
    ----------
    facility_day : pd.DataFrame
        Facility-day data from ``process.aggregate()``.
    facility_var, date_var, case_var : str
        Column names.
    exposure_var : str
        Continuous exposure column (default ``"exposure"``).
    modifier_var : str
        Binary modifier column (default ``"modifier"``).
    n_lags : int
        Number of distributed lags (default 8).
    spline_df : int
        Degrees of freedom for lag spline reduction (default 3).
    run_cbp : bool
        Run Circular Block Permutation test (default False).
    n_perm_cbp : int
        CBP permutation count (default 499).
    alpha : float
        Significance threshold for display (default 0.05).
    verbose : bool
        Print progress (default True).

    Returns
    -------
    dict
        p_recommended, p_cauchy, p_wald, p_cbp, cum_gamma, z_mu,
        coef_table, n_facilities, n_strata, elapsed.
    """
    t0 = time.time()

    data = facility_day.copy()
    data[date_var] = pd.to_datetime(data[date_var])

    n_facilities = data[facility_var].nunique()
    if verbose:
        print(f"[Analyze] {n_facilities} facilities | "
              f"{int(data[case_var].sum()):,} cases")

    # Step A: prepare lag matrices + strata
    prep = _prepare(data, facility_var, date_var, case_var,
                    exposure_var, modifier_var, n_lags)
    d = prep["data"]

    x_cols  = [f"x_lag{l}" for l in range(n_lags)]
    z_cols = [f"z_lag{l}"  for l in range(n_lags)]
    x_mat   = d[x_cols].to_numpy(dtype=float)
    z_mat  = d[z_cols].to_numpy(dtype=float)
    X = np.hstack([x_mat, z_mat, x_mat * z_mat])
    y = d["outcome"].to_numpy(dtype=float)
    g = d["_stratum"].to_numpy(dtype=int)
    Y_tot = np.bincount(g, weights=y)

    # Step B: fit via Newton-Raphson
    fit = _newton(X, g, y, Y_tot)
    if not fit["converged"]:
        raise RuntimeError("[Analyze] Newton-Raphson did not converge.")

    theta, V_model, scores = fit["theta"], fit["V"], fit["scores"]

    # Step C: sandwich variance (Lin & Wei 1989)
    fac_codes = d["_facility"].to_numpy(dtype=int)
    n_fac = fac_codes.max() + 1
    M = np.zeros((X.shape[1], X.shape[1]))
    for f in range(n_fac):
        idx = np.where(fac_codes == f)[0]
        Si  = scores[idx].sum(axis=0)
        M  += np.outer(Si, Si)
    V_sw = V_model @ M @ V_model

    # Step D: spline Wald test on γ (interaction coefficients)
    gamma_idx  = slice(2 * n_lags, 3 * n_lags)
    coef_gamma = theta[gamma_idx]
    V_gamma    = V_sw[gamma_idx, gamma_idx]

    B = _ns_basis(np.arange(n_lags, dtype=float), spline_df)
    BtB_inv   = np.linalg.inv(B.T @ B)
    theta_hat = BtB_inv @ B.T @ coef_gamma
    V_theta   = BtB_inv @ B.T @ V_gamma @ B @ BtB_inv

    W_sp      = float(theta_hat @ np.linalg.solve(V_theta, theta_hat))
    p_wald    = float(chi2.sf(W_sp, df=spline_df))

    # Step E: cumulative z_μ
    cum_gamma = float(coef_gamma.mean())
    var_cum   = float(np.ones(n_lags) / n_lags @ V_gamma @ np.ones(n_lags) / n_lags)
    z_mu      = cum_gamma / np.sqrt(max(var_cum, 1e-15))
    p_cum     = float(2 * norm.sf(abs(z_mu)))

    # Step F: Cauchy combination
    p_cauchy = _cauchy([p_wald, p_cum])

    if verbose:
        print(f"[Analyze] p_wald={p_wald:.4f} | "
              f"p_cauchy={p_cauchy:.4f} | "
              f"cum_gamma={cum_gamma:.4f}")

    # Step G: optional CBP
    p_cbp = None
    if run_cbp:
        p_cbp = _cbp(data, theta, V_sw, facility_var, date_var, case_var,
                     exposure_var, modifier_var, n_lags, spline_df, n_perm_cbp, verbose)

    p_recommended = p_cbp if (run_cbp and p_cbp is not None) else p_cauchy
    elapsed = time.time() - t0

    if verbose:
        star = " *" if p_recommended < alpha else ""
        print(f"[Analyze] p_recommended={p_recommended:.4f}{star}  [{elapsed:.1f}s]")

    se_sw = np.sqrt(np.maximum(0, np.diag(V_sw)))
    coef_table = pd.DataFrame({
        "lag":       list(range(n_lags)),
        "beta_exposure": theta[:n_lags],
        "beta_modifier":  theta[n_lags:2*n_lags],
        "gamma":     coef_gamma,
        "se_gamma":  se_sw[gamma_idx],
    })

    return {
        "p_recommended": p_recommended,
        "p_cauchy":      p_cauchy,
        "p_wald":        p_wald,
        "p_cbp":         p_cbp,
        "cum_gamma":     cum_gamma,
        "z_mu":          z_mu,
        "coef_table":    coef_table,
        "n_facilities":  n_facilities,
        "n_strata":      int(g.max()) + 1,
        "elapsed":       elapsed,
    }


def run_all_states(
    parquet_dir: Optional[str] = None,
    data: Optional[pd.DataFrame] = None,
    out_dir: str = "results",
    states: Optional[List[str]] = None,
    backend: str = "memory",
    n_lags: int = 8,
    spline_df: int = 3,
    run_cbp: bool = False,
    alpha: float = 0.05,
    verbose: bool = True,
) -> pd.DataFrame:
    """Run the full pipeline (load → process → analyze) for all states.

    Parameters
    ----------
    parquet_dir : str, optional
        Required when ``backend="duckdb"``.
    data : pd.DataFrame, optional
        Required when ``backend="memory"``.
    out_dir : str
        Directory for per-state CSV results (default ``"results"``).
    states : list of str, optional
        States to run. Inferred from Parquet partitions or data if None.
    backend : str
        ``"memory"`` or ``"duckdb"``.
    n_lags, spline_df, run_cbp, alpha, verbose
        Passed to :func:`run`.

    Returns
    -------
    pd.DataFrame
        One row per state with all result columns.
    """
    from .process import aggregate

    Path(out_dir).mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    if states is None:
        if backend == "duckdb":
            states = _infer_states(parquet_dir)
        elif data is not None and "state" in data.columns:
            states = sorted(data["state"].unique().tolist())
        else:
            states = ["ALL"]

    if verbose:
        print(f"[Pipeline] {len(states)} states | backend={backend}")

    rows = []
    for i, state in enumerate(states, 1):
        if verbose:
            print(f"\n--- [{i}/{len(states)}] {state} ---")
        try:
            # Step 1+2: load + process
            state_data = (data[data["state"] == state]
                          if (data is not None and state != "ALL") else data)
            fac_day = aggregate(
                data=state_data,
                parquet_dir=parquet_dir,
                state=state,
                backend=backend,
                n_lags=n_lags,
                verbose=verbose,
            )
            # Step 3: analyze
            res = run(fac_day, n_lags=n_lags, spline_df=spline_df,
                      run_cbp=run_cbp, alpha=alpha, verbose=verbose)
            row = {"state": state, **{k: v for k, v in res.items()
                                      if k != "coef_table"}}
        except Exception as exc:
            if verbose:
                print(f"[Analyze] ERROR: {exc}")
            row = {"state": state}

        rows.append(row)
        pd.DataFrame([row]).to_csv(
            Path(out_dir) / f"results_{state}.csv", index=False)

    summary = pd.DataFrame(rows)
    summary.to_csv(Path(out_dir) / "results_all_states.csv", index=False)

    if verbose:
        n_sig = (summary.get("p_recommended", pd.Series(dtype=float)) < alpha).sum()
        print(f"\n[Pipeline] Done: {len(states)} states | "
              f"{n_sig} significant | {time.time()-t0:.1f}s")

    return summary


# ══════════════════════════════════════════════════════════════════════════════
# INTERNALS
# ══════════════════════════════════════════════════════════════════════════════

def _prepare(data, facility_var, date_var, case_var, exposure_var, modifier_var, n_lags):
    df = data[[facility_var, date_var, case_var, exposure_var, modifier_var]].copy()
    df[date_var] = pd.to_datetime(df[date_var]).dt.date
    df = df.sort_values([facility_var, date_var]).reset_index(drop=True)

    fac   = df[facility_var].astype(str).values
    y     = df[case_var].astype(float).values
    x     = df[exposure_var].astype(float).values
    z     = df[modifier_var].astype(int).values
    dt    = pd.to_datetime(df[date_var])

    fac_codes, _ = pd.factorize(fac, sort=False)
    n = len(df)
    x_lag  = np.full((n, n_lags), np.nan)
    z_lag   = np.full((n, n_lags), np.nan)
    day_within = np.zeros(n, dtype=int)

    starts = np.where(np.diff(np.concatenate([[fac_codes[0]-1], fac_codes])) != 0)[0]
    ends   = np.concatenate([starts[1:], [n]])

    for s, e in zip(starts, ends):
        rng = np.arange(s, e)
        n_f = len(rng)
        day_within[rng] = np.arange(n_f)
        for l in range(n_lags):
            if l < n_f:
                x_lag[rng[l:], l] = x[rng[:n_f-l]]
                z_lag[rng[l:], l] = z[rng[:n_f-l]]

    keep = day_within >= n_lags - 1
    x_cols  = [f"x_lag{l}" for l in range(n_lags)]
    z_cols = [f"z_lag{l}"  for l in range(n_lags)]

    strata_str = (
        fac + "_" +
        dt.dt.year.astype(str).values + "_" +
        dt.dt.month.astype(str).str.zfill(2).values + "_" +
        dt.dt.day_of_week.astype(str).values
    )

    out = pd.DataFrame({"_facility": fac_codes[keep], "outcome": y[keep]})
    for i, col in enumerate(x_cols):
        out[col] = x_lag[keep, i]
    for i, col in enumerate(z_cols):
        out[col] = z_lag[keep, i]

    strat_codes, _ = pd.factorize(strata_str[keep], sort=False)
    Y_per_s = np.bincount(strat_codes, weights=out["outcome"].values)
    n_per_s = np.bincount(strat_codes)
    keep2   = (Y_per_s > 0) & (n_per_s > 1)
    out     = out[keep2[strat_codes]].reset_index(drop=True)

    if len(out) == 0:
        raise ValueError("No informative strata after filtering.")

    strat2, _ = pd.factorize(strat_codes[keep2[strat_codes]], sort=False)
    out["_stratum"] = strat2

    return {"data": out}


def _newton(X, g, y, Y_tot, maxit=100, tol=1e-9):
    n, p = X.shape
    Xy   = X.T @ y

    def _eval(theta):
        eta  = X @ theta;  eta -= eta.max()
        w0   = np.exp(eta)
        Sg   = np.bincount(g, weights=w0)
        if not np.all(np.isfinite(Sg)) or np.any(Sg <= 0):
            return None
        pvec = w0 / Sg[g]
        ll   = (y * eta).sum() - (Y_tot * np.log(Sg)).sum()
        if not np.isfinite(ll):
            return None
        wt     = Y_tot[g] * pvec
        grad   = Xy - X.T @ wt
        WX     = pvec[:, None] * X
        M      = np.zeros((int(g.max()) + 1, p))
        np.add.at(M, g, WX)
        sqY    = np.sqrt(Y_tot)
        info   = (X * wt[:, None]).T @ X - (sqY[:, None] * M).T @ (sqY[:, None] * M)
        scores = X * (y - wt)[:, None]
        return {"ll": ll, "grad": grad, "info": info, "scores": scores}

    theta = np.zeros(p)
    cur   = _eval(theta)
    if cur is None:
        return {"converged": False}

    for _ in range(maxit):
        try:
            step = solve(cur["info"], cur["grad"])
        except Exception:
            break
        if not np.all(np.isfinite(step)):
            break
        lam, cand = 1.0, None
        for _ in range(31):
            tmp = _eval(theta + lam * step)
            if tmp is not None and tmp["ll"] >= cur["ll"] - 1e-12:
                cand = tmp;  break
            lam /= 2
        if cand is None:
            break
        ll_change = cand["ll"] - cur["ll"]
        theta = theta + lam * step
        cur   = cand
        if ll_change < tol * (abs(cur["ll"]) + tol):
            break

    try:
        V = np.linalg.inv(cur["info"])
    except Exception:
        return {"converged": False}

    return {"converged": True, "theta": theta, "V": V, "scores": cur["scores"]}


def _cauchy(pvals):
    p = np.asarray([v for v in pvals if not np.isnan(v)], dtype=float)
    if len(p) == 0:
        return float("nan")
    w = np.ones(len(p)) / len(p)
    T = np.sum(w * np.tan((0.5 - p) * np.pi))
    return float(0.5 - np.arctan(T) / np.pi)


def _ns_basis(x, df):
    from scipy.interpolate import BSpline
    knots     = np.linspace(x[0], x[-1], df + 1)[1:-1]
    all_knots = np.concatenate([[x[0]] * 4, knots, [x[-1]] * 4])
    B = np.zeros((len(x), df))
    for j in range(df):
        c = np.zeros(len(all_knots) - 4)
        if j < len(c):
            c[j] = 1.0
        B[:, j] = BSpline(all_knots, c, 3)(x)
    return B


def _cbp(data, theta_obs, V_sw_obs, facility_var, date_var, case_var,
         exposure_var, modifier_var, n_lags, spline_df, n_perm, verbose):
    gamma_idx = slice(2 * n_lags, 3 * n_lags)

    def _stat(theta, V_sw):
        cg = theta[gamma_idx];  Vg = V_sw[gamma_idx, gamma_idx]
        B = _ns_basis(np.arange(n_lags, dtype=float), spline_df)
        Bi = np.linalg.inv(B.T @ B)
        th = Bi @ B.T @ cg
        Vt = Bi @ B.T @ Vg @ B @ Bi
        try:
            return float(th @ np.linalg.solve(Vt, th))
        except Exception:
            return float("nan")

    T_obs = _stat(theta_obs, V_sw_obs)
    facs  = data[facility_var].unique()
    rng   = np.random.default_rng(0)
    exceed, done = 0, 0

    for b in range(n_perm):
        dp = data.copy()
        for fac in facs:
            idx   = dp[facility_var] == fac
            shift = rng.integers(0, idx.sum())
            dp.loc[idx, exposure_var] = np.roll(data.loc[idx, exposure_var].values, shift)
            dp.loc[idx, modifier_var]  = np.roll(data.loc[idx, modifier_var].values,  shift)
        try:
            prep = _prepare(dp, facility_var, date_var, case_var,
                            exposure_var, modifier_var, n_lags)
            d2   = prep["data"]
            x_   = d2[[f"x_lag{l}" for l in range(n_lags)]].to_numpy(dtype=float)
            z_   = d2[[f"z_lag{l}"  for l in range(n_lags)]].to_numpy(dtype=float)
            X2   = np.hstack([x_, z_, x_ * z_])
            y2   = d2["outcome"].to_numpy(dtype=float)
            g2   = d2["_stratum"].to_numpy(dtype=int)
            Y2   = np.bincount(g2, weights=y2)
            f2   = _newton(X2, g2, y2, Y2)
            if not f2["converged"]:
                continue
            fac2 = d2["_facility"].to_numpy(dtype=int)
            M2   = np.zeros((X2.shape[1], X2.shape[1]))
            for fid in range(fac2.max() + 1):
                Si = f2["scores"][fac2 == fid].sum(axis=0)
                M2 += np.outer(Si, Si)
            V2 = f2["V"] @ M2 @ f2["V"]
            T_p = _stat(f2["theta"], V2)
        except Exception:
            continue
        done += 1
        if np.isfinite(T_p) and T_p >= T_obs:
            exceed += 1
        if done >= 49 and exceed >= 10:
            break

    p = (exceed + 1) / (done + 1) if done > 0 else float("nan")
    if verbose:
        print(f"[Analyze] CBP: p={p:.4f} ({exceed}/{done} exceed)")
    return p


def _infer_states(parquet_dir):
    root   = Path(parquet_dir)
    states = [p.name.split("=", 1)[1]
              for p in sorted(root.iterdir())
              if p.is_dir() and p.name.startswith("state=")]
    if not states:
        states = sorted(p.name for p in root.iterdir() if p.is_dir())
    if not states:
        raise ValueError(f"No state partitions found in {parquet_dir}")
    return states
