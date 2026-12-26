"""Hot-reloading LightGBM model loader and live z-score drift calculator."""

import json
import logging
import os
from pathlib import Path

import lightgbm as lgb

from shared.features import FEATURE_NAMES, features_to_vector

log = logging.getLogger("inference")


class ModelReloader:
    def __init__(self, model_dir: str):
        self.model_path = Path(model_dir) / "model.txt"
        self.meta_path = Path(model_dir) / "metadata.json"
        self._mtime, self.booster, self.meta = None, None, {}
        self.maybe_reload()

    def maybe_reload(self):
        if not self.model_path.exists():
            return
        mtime = os.path.getmtime(self.model_path)
        if mtime == self._mtime:
            return
        try:
            booster = lgb.Booster(model_file=str(self.model_path))
            meta = json.loads(self.meta_path.read_text())
            assert meta["feature_names"] == FEATURE_NAMES, "Feature schema mismatch"
            self.booster, self.meta, self._mtime = booster, meta, mtime
            log.info("Loaded model v%s (run=%s)", meta.get("version"), meta.get("run_id"))
        except Exception as exc:  # noqa: BLE001
            log.error("Hot-reload failed, keeping active model: %s", exc)

    def predict(self, features: dict[str, float]) -> float:
        return float(self.booster.predict([features_to_vector(features)], num_threads=1)[0]) # type: ignore

    def drift_zscores(self, features: dict[str, float]) -> dict[str, float]:
        stats = self.meta.get("feature_stats", {})
        return {
            f: (features[f] - stats[f]["mean"]) / stats[f]["std"] if stats.get(f, {}).get("std", 0) > 0 else 0.0
            for f in FEATURE_NAMES
        }
