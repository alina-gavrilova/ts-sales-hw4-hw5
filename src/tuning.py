"""Перебор кандидатов DeepAR по validation (обученные модели кэшируются)."""
import json
import time
from pathlib import Path

import pandas as pd
from gluonts.torch.model.predictor import PyTorchPredictor

from evaluation import metrics
from model import rolling_forecast, train_deepar


def run_candidates(candidates, base_params, train_ds, val_ds, n_items, horizon, seed, patience,
                   panel, first_sale, eval_items, val_origins, item_index, cache_dir, use_cache=True):
    cache_dir = Path(cache_dir)
    rows, predictors = [], {}
    for name, override in candidates.items():
        params = {**base_params, **override}
        folder = cache_dir / name
        meta_file = folder / "meta.json"
        if use_cache and meta_file.exists() and (folder / "predictor").exists():
            meta = json.loads(meta_file.read_text())
            if meta["params"] == params:
                predictors[name] = PyTorchPredictor.deserialize(folder / "predictor")
                rows.append({"candidate": name, **meta["val_metrics"], "train_seconds": meta["train_seconds"]})
                continue
        start = time.perf_counter()
        predictor = train_deepar(params, train_ds, val_ds, n_items, horizon, seed, patience)
        seconds = time.perf_counter() - start
        fc = rolling_forecast(predictor, panel, first_sale, eval_items, val_origins, horizon,
                              item_index, params["num_samples"])
        m = metrics(fc)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "predictor").mkdir(exist_ok=True)
        predictor.serialize(folder / "predictor")
        meta_file.write_text(json.dumps({"params": params, "val_metrics": m, "train_seconds": seconds}, indent=1))
        predictors[name] = predictor
        rows.append({"candidate": name, **m, "train_seconds": seconds})
    return pd.DataFrame(rows).set_index("candidate"), predictors
