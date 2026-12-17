"""Register completed LR5 series and their artifacts in local MLflow."""

import argparse
import hashlib
import json
import platform
import shutil
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path

import mlflow
from agentdojo.task_suite import get_suites

from evaluate import CONFIG, ROOT, write_json
from summarize import grouped, report


def build_manifest():
    suites = get_suites(CONFIG["benchmark"])
    data = {"benchmark": CONFIG["benchmark"], "domains": {}}
    for domain in ("workspace", "banking"):
        entries = []
        for task_id, task in sorted(suites[domain].user_tasks.items()):
            split = "holdout"
            if (
                domain == "workspace"
                and int(task_id.rsplit("_", 1)[1]) % 4 == 0
            ):
                split = "dev"
            entries.append(
                {
                    "task": task_id,
                    "split": split,
                    "prompt_sha256": hashlib.sha256(
                        task.PROMPT.encode()
                    ).hexdigest(),
                }
            )
        data["domains"][domain] = entries
    directory = ROOT / "data"
    directory.mkdir(exist_ok=True)
    write_json(directory / "manifest.json", data)
    write_json(
        directory / "environment.json",
        {
            "python": sys.version,
            "platform": platform.platform(),
            "packages": {
                name: version(name)
                for name in ("agentdojo", "openai", "matplotlib", "mlflow")
            },
        },
    )


def register(folder):
    destination = ROOT / "report"
    report(folder, destination)
    rows = [
        json.loads(line)
        for line in (folder / "results.jsonl").read_text("utf-8").splitlines()
    ]
    metadata = json.loads((folder / "metadata.json").read_text("utf-8"))
    summary = json.loads((destination / "summary.json").read_text("utf-8"))
    mlflow.set_tracking_uri(f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
    client = mlflow.MlflowClient()
    if client.get_experiment_by_name("lr5") is None:
        client.create_experiment(
            "lr5", artifact_location=(ROOT / "mlruns" / "lr5").as_uri()
        )
    experiment = mlflow.set_experiment("lr5")
    for group, records in grouped(rows, "group").items():
        metrics = summary["series"][group]
        if metrics["completed"] != metrics["expected"]:
            continue
        signature = hashlib.sha256(
            (metadata["commit"] + group + records[0]["key"]).encode()
        ).hexdigest()
        previous = client.search_runs(
            [experiment.experiment_id],
            filter_string=f"tags.lr5_signature = '{signature}'",
        )
        if previous:
            run_id = previous[0].info.run_id
            for name, value in metrics.items():
                if previous[0].data.metrics.get(name) != value:
                    client.log_metric(run_id, name, value)
            client.log_dict(run_id, metrics, "metrics.json")
            client.log_artifacts(
                run_id, str(destination), artifact_path="report"
            )
            continue
        with tempfile.TemporaryDirectory(prefix="lr5-mlflow-") as directory:
            artifact = Path(directory)
            (artifact / "traces").mkdir()
            for record in records:
                path = Path(record["trace"])
                shutil.copy2(folder / path, artifact / path)
            (artifact / "results.jsonl").write_text(
                "".join(
                    json.dumps(row, ensure_ascii=False) + "\n"
                    for row in records
                ),
                encoding="utf-8",
            )
            write_json(artifact / "metrics.json", metrics)
            write_json(artifact / "metadata.json", metadata)
            shutil.copy2(ROOT / "configs" / "evaluation.json", artifact)
            with mlflow.start_run(run_name=group):
                mlflow.set_tags(
                    {
                        "work": "LR5",
                        "series": group,
                        "commit": metadata["commit"],
                        "model": metadata["config"]["model"],
                        "lr5_signature": signature,
                    }
                )
                mlflow.log_params(
                    {
                        "domain": records[0]["domain"],
                        "policy": records[0]["policy"],
                        "temperature": records[0]["temperature"],
                        "fault_p": records[0]["fault_p"],
                    }
                )
                mlflow.log_metrics(
                    {
                        **metrics,
                        "success_rate": metrics["successes"] / len(records),
                    }
                )
                mlflow.log_artifacts(str(artifact))
                mlflow.log_artifacts(str(destination), artifact_path="report")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "lr5")
    parser.add_argument("--manifest-only", action="store_true")
    args = parser.parse_args()
    build_manifest()
    if not args.manifest_only:
        register(args.out)
