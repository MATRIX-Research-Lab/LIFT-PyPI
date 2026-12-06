# lift-dlm

Python implementation of the Lag Interaction Framework for Testing (LIFT).
The package tests whether a binary time-varying modifier $Z$ (for example, an extreme heat event) modifies the distributed-lag association between a continuous exposure $X$ (for example, wildfire-related PM2.5) and an outcome, using a time-stratified case-crossover design analyzed with conditional Poisson regression on facility-day counts.

An R implementation is available at [MATRIX-Research-Lab/LIFT](https://github.com/MATRIX-Research-Lab/LIFT).

## Installation

```bash
pip install lift-dlm
```

Dependencies: `pandas`, `numpy`, `scipy`, `pyarrow`, `duckdb`.

## Usage

```python
import lift_dlm.load    as load
import lift_dlm.process as process
import lift_dlm.analyze as analyze

# Step 1: load patient-day data
df = load.simulate(n_rows=10_000)          # synthetic data with columns pm25 and ehe
# df = load.from_csv("patient_day.csv")
# df = load.from_parquet("parquet/", state="TX")

# Step 2: aggregate patient-day records to facility-day counts
fac_day = process.aggregate(data=df, exposure_var="pm25", modifier_var="ehe")

# Step 3: fit the interaction model and test H0: gamma = 0
result = analyze.run(fac_day, n_lags=8, spline_df=3)
print(result["p_recommended"])
```

## Model

For facility $f$, day $t$, and stratum $s$ (facility by year by month by day of week),

$$
\log \mathrm{E}[Y_{ft} \mid s] = \alpha_s + \sum_{\ell=0}^{L-1} \beta_\ell X_{f,t-\ell} + \sum_{\ell=0}^{L-1} \delta_\ell Z_{f,t-\ell} + \sum_{\ell=0}^{L-1} \gamma_\ell X_{f,t-\ell} Z_{f,t-\ell}.
$$

The null hypothesis is $H_0: \gamma_0 = \cdots = \gamma_{L-1} = 0$.

- **Estimation:** Newton-Raphson for the conditional Poisson likelihood, which is equivalent to conditional logistic regression when each matched set contains one case (Armstrong et al., 2014).
- **Variance:** sandwich estimator clustered by facility (Lin and Wei, 1989).
- **Tests:** a Wald test on a cubic B-spline projection of $\gamma$ with `spline_df` degrees of freedom, and a test of the cumulative interaction $\bar\gamma = L^{-1}\sum_\ell \gamma_\ell$. The two P values are combined with the Cauchy combination test (Liu and Xie, 2020).
- **Permutation:** with `run_cbp=True`, a circular block permutation that shifts $X$ and $Z$ jointly within facility, preserving their correlation.

## Functions

| Module | Function | Description |
|---|---|---|
| `load` | `simulate(n_rows, states, seed)` | Synthetic patient-day data |
| `load` | `from_csv(path, state)` | Read a patient-day CSV |
| `load` | `from_parquet(parquet_dir, state)` | Read one state from Hive-partitioned Parquet through DuckDB |
| `load` | `to_parquet(csv_path, parquet_dir)` | Convert a CSV to Hive-partitioned Parquet |
| `process` | `aggregate(data, exposure_var, modifier_var, backend)` | Patient-day to facility-day aggregation (`"memory"` or `"duckdb"`) |
| `process` | `validate(data, exposure_var, modifier_var)` | Schema and range checks |
| `analyze` | `run(facility_day, n_lags, spline_df, run_cbp)` | Fit the model for one state |
| `analyze` | `run_all_states(data or parquet_dir, out_dir)` | Run each state and write CSV summaries |

`analyze.run` returns a dictionary with `p_recommended` (the permutation P value when `run_cbp=True`, otherwise the Cauchy-combined P value), `p_cauchy`, `p_wald`, `p_cbp`, `cum_gamma`, `z_mu`, `coef_table` (lag-specific `beta_exposure`, `beta_modifier`, `gamma`, `se_gamma`), `n_facilities`, `n_strata`, and `elapsed`.

## Large data

Convert the patient-day file to Parquet once and run all states through DuckDB, which reads one state partition at a time:

```python
load.to_parquet("patient_day.csv", "parquet/")
summary = analyze.run_all_states(parquet_dir="parquet/", backend="duckdb", out_dir="results/")
```

## Development

`environment.yml` lists the top-level dependencies and `conda-lock.yml` pins them for osx-arm64 and linux-64:

```bash
conda-lock install --name lift-py conda-lock.yml
conda activate lift-py
pip install --no-deps -e .
pytest
```

## References

- Armstrong BG, Gasparrini A, Tobias A. Conditional Poisson models: a flexible alternative to conditional logistic case cross-over analysis. *BMC Med Res Methodol*. 2014;14:122.
- Lin DY, Wei LJ. The robust inference for the Cox proportional hazards model. *J Am Stat Assoc*. 1989;84(408):1074-1078.
- Liu Y, Xie J. Cauchy combination test: a powerful test with analytic p-value calculation under arbitrary dependency structures. *J Am Stat Assoc*. 2020;115(529):393-402.

## License

MIT
