"""Export the MLflow @champion LightGBM booster and metadata to model_artifacts/."""

import json
import sys
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mlflow
from mlflow.tracking import MlflowClient

from shared.features import FEATURE_NAMES
from training.train_baseline import TRACKING_URI
from training.train_lgbm import MODEL_NAME

OUT = Path("model_artifacts")


def main():
    mlflow.set_tracking_uri(TRACKING_URI)
    client = MlflowClient(TRACKING_URI)
    mv = client.get_model_version_by_alias(MODEL_NAME, "champion")
    run = client.get_run(mv.run_id) # type: ignore

    OUT.mkdir(exist_ok=True)
    mlflow.lightgbm.load_model(f"models:/{MODEL_NAME}@champion").save_model(str(OUT / "model.txt")) # type: ignore
    metadata = {
        "version": str(mv.version),
        "run_id": mv.run_id,
        "trained_at": datetime.fromtimestamp(run.info.start_time / 1000, tz=UTC).isoformat(),
        "feature_names": FEATURE_NAMES,
        "feature_stats": mlflow.artifacts.load_dict(f"runs:/{mv.run_id}/feature_stats.json"), # type: ignore
    }
    (OUT / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Exported champion v{mv.version} -> {OUT / 'model.txt'}, {OUT / 'metadata.json'}")


if __name__ == "__main__":
    main()
