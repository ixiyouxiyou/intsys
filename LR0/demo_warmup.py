"""Compare the median pruner warmup settings for LR0 defence question 6."""

import csv
import json
from collections import Counter
from datetime import datetime
from time import perf_counter

import mlflow
import optuna

from search import ROOT, objective


def main():
    output = ROOT / "runs" / f"demo_warmup_{datetime.now():%Y%m%d-%H%M%S-%f}"
    output.mkdir(parents=True)
    mlflow.set_tracking_uri(f"sqlite:///{(output / 'mlflow.db').as_posix()}")
    experiment_id = mlflow.create_experiment(
        "lr0_question6", artifact_location=(output / "artifacts").as_uri()
    )
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    print("Prediction: warmup=15 will generally execute more epochs and take longer.")
    rows = []
    summary = []
    parameters = []
    for warmup in (5, 15):
        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=42),
            pruner=optuna.pruners.MedianPruner(
                n_startup_trials=5, n_warmup_steps=warmup
            ),
        )
        print(f"Running 10 trials with n_warmup_steps={warmup}", flush=True)
        with mlflow.start_run(experiment_id=experiment_id, run_name=f"warmup-{warmup}"):
            started = perf_counter()
            study.optimize(objective, n_trials=10, callbacks=[show_trial])
            seconds = round(perf_counter() - started, 2)

        group = [
            {
                "warmup": warmup,
                "trial": trial.number,
                "state": trial.state.name,
                "epochs": len(trial.intermediate_values),
            }
            for trial in study.trials
        ]
        states = Counter(row["state"] for row in group)
        summary.append({
            "warmup": warmup,
            "trials": len(group),
            "complete": states["COMPLETE"],
            "pruned": states["PRUNED"],
            "epochs": sum(row["epochs"] for row in group),
            "seconds": seconds,
        })
        rows.extend(group)
        parameters.append([trial.params for trial in study.trials])

    with (output / "trials.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    result = {"same_trial_parameters": parameters[0] == parameters[1], "groups": summary}
    encoded_result = json.dumps(result, indent=2)
    (output / "summary.json").write_text(encoded_result + "\n", encoding="utf-8")
    print(encoded_result)
    print(f"Results: {output}")


def show_trial(study, trial):
    print(
        f"  trial {trial.number}: {trial.state.name}, "
        f"{len(trial.intermediate_values)} epochs",
        flush=True,
    )


if __name__ == "__main__":
    main()
