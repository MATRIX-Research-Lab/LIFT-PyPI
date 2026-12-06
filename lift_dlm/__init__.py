"""
lift_dlm: Lag Interaction Framework for Testing (LIFT).

Tests whether a binary time-varying modifier changes the distributed-lag
association between a continuous exposure and an outcome in case-crossover
data analyzed at the facility-day level.

Three steps, one package:

    Step 1  load.py     simulate, from_csv, from_parquet, to_parquet
    Step 2  process.py  aggregate (patient-day to facility-day), validate
    Step 3  analyze.py  run (main function), run_all_states

Typical usage
-------------
    import lift_dlm.load    as load
    import lift_dlm.process as process
    import lift_dlm.analyze as analyze

    df      = load.simulate(n_rows=10_000)
    fac_day = process.aggregate(data=df)
    result  = analyze.run(fac_day)
    print(result["p_recommended"])
"""

from . import load, process, analyze

__version__ = "0.2.0"
__all__ = ["load", "process", "analyze"]
