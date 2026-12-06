import numpy as np

import lift_dlm.analyze as analyze
import lift_dlm.load as load
import lift_dlm.process as process


def test_simulate_aggregate_run():
    df = load.simulate(n_rows=20_000, seed=1, verbose=False)
    assert process.validate(df, verbose=False)

    fac_day = process.aggregate(data=df, verbose=False)
    assert {"facility", "date", "n_cases", "exposure", "modifier"} <= set(fac_day.columns)

    res = analyze.run(fac_day, n_lags=4, spline_df=3, verbose=False)
    for key in ("p_recommended", "p_cauchy", "p_wald"):
        assert 0.0 <= res[key] <= 1.0
    assert list(res["coef_table"].columns) == [
        "lag", "beta_exposure", "beta_modifier", "gamma", "se_gamma"]
    assert np.isfinite(res["cum_gamma"])


def test_newton_iterates_to_convergence():
    df = load.simulate(n_rows=20_000, seed=1, verbose=False)
    fac_day = process.aggregate(data=df, verbose=False)
    d = analyze._prepare(fac_day, "facility", "date", "n_cases",
                         "exposure", "modifier", 4)["data"]
    x = d[[f"x_lag{l}" for l in range(4)]].to_numpy(dtype=float)
    z = d[[f"z_lag{l}" for l in range(4)]].to_numpy(dtype=float)
    X = np.hstack([x, z, x * z])
    y = d["outcome"].to_numpy(dtype=float)
    g = d["_stratum"].to_numpy(dtype=int)
    Y_tot = np.bincount(g, weights=y)

    one_step = analyze._newton(X, g, y, Y_tot, maxit=1)
    fit = analyze._newton(X, g, y, Y_tot, maxit=100)
    refit = analyze._newton(X, g, y, Y_tot, maxit=200)
    assert fit["converged"]
    assert not np.allclose(fit["theta"], one_step["theta"])
    np.testing.assert_allclose(fit["theta"], refit["theta"], rtol=1e-6, atol=1e-8)
