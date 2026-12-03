"""Production monitoring: score live traces automatically with registered scorers.

Scorers registered on an experiment and started with a sampling rate run on the traces that
arrive there; their assessments appear on each trace in the MLflow UI and can be charted over
time. Allow 15 to 20 minutes for the first results.

Recommended sampling: 1.0 for safety and code scorers (cheap or critical), 0.05 to 0.2 for
expensive LLM judges. When traces are stored in Unity Catalog, monitoring reads them through a
SQL warehouse, set here with `warehouse_id`.
"""

from __future__ import annotations

from typing import Any


def start_monitoring(
    experiment_name: str,
    scorers: dict[str, Any],
    *,
    sample_rates: dict[str, float] | None = None,
    default_rate: float = 1.0,
    warehouse_id: str | None = None,
    filter_string: str | None = None,
) -> dict[str, float]:
    """Register (or update) and start each scorer on the experiment. Idempotent.

    Returns the sampling rate applied per scorer name.
    """
    import mlflow
    from mlflow.genai.scorers import ScorerSamplingConfig, list_scorers

    experiment = mlflow.set_experiment(experiment_name)
    if warehouse_id:
        from mlflow.tracing import set_databricks_monitoring_sql_warehouse_id

        set_databricks_monitoring_sql_warehouse_id(sql_warehouse_id=warehouse_id,
                                                   experiment_id=experiment.experiment_id)
    existing = {s.name: s for s in list_scorers(experiment_id=experiment.experiment_id)}
    applied: dict[str, float] = {}
    for name, scorer in scorers.items():
        rate = (sample_rates or {}).get(name, default_rate)
        config = ScorerSamplingConfig(sample_rate=rate, filter_string=filter_string)
        if name in existing:
            existing[name].update(name=name, experiment_id=experiment.experiment_id, sampling_config=config)
        else:
            registered = scorer.register(name=name, experiment_id=experiment.experiment_id)
            registered.start(name=name, experiment_id=experiment.experiment_id, sampling_config=config)
        applied[name] = rate
    return applied


def stop_monitoring(experiment_name: str, names: list[str] | None = None) -> list[str]:
    """Stop (sample rate 0) the named scorers, or all of them; they stay registered."""
    import mlflow
    from mlflow.genai.scorers import list_scorers

    experiment = mlflow.set_experiment(experiment_name)
    stopped = []
    for scorer in list_scorers(experiment_id=experiment.experiment_id):
        if names is None or scorer.name in names:
            scorer.stop(name=scorer.name, experiment_id=experiment.experiment_id)
            stopped.append(scorer.name)
    return stopped
