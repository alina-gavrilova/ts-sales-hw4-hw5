"""DeepAR из GluonTS и rolling-origin прогноз."""
import numpy as np
import pandas as pd
from gluonts.dataset.common import ListDataset
from gluonts.torch.distributions import NegativeBinomialOutput, StudentTOutput
from gluonts.torch.model.deepar import DeepAREstimator
from lightning.pytorch import seed_everything
from lightning.pytorch.callbacks import EarlyStopping

DISTRIBUTIONS = {"negbin": NegativeBinomialOutput, "student_t": StudentTOutput}


def make_dataset(panel, first_sale, items, end, item_index):
    # ряд товара идёт с первой продажи до даты end включительно
    entries = []
    for item in items:
        s = panel.loc[first_sale[item]:end, item]
        entries.append({
            "start": s.index[0],
            "target": s.to_numpy(dtype=np.float32),
            "feat_static_cat": [item_index[item]],
            "item_id": item,
        })
    return ListDataset(entries, freq="D")


def train_deepar(params, train_ds, val_ds, n_items, horizon, seed, patience=5):
    # GluonTS сам оставляет эпоху с лучшим val_loss (последнее окно validation)
    seed_everything(seed, workers=True, verbose=False)
    p = dict(params)
    estimator = DeepAREstimator(
        freq="D",
        prediction_length=horizon,
        context_length=p["context_length"],
        num_layers=p["num_layers"],
        hidden_size=p["hidden_size"],
        dropout_rate=p["dropout_rate"],
        lr=p["lr"],
        batch_size=p["batch_size"],
        num_batches_per_epoch=p["num_batches_per_epoch"],
        num_feat_static_cat=1,
        cardinality=[n_items],
        embedding_dimension=[p["embedding_dim"]],
        distr_output=DISTRIBUTIONS[p["distribution"]](),
        scaling=True,
        num_parallel_samples=p["num_samples"],
        trainer_kwargs={
            "max_epochs": p["epochs"],
            "accelerator": "cpu",
            "logger": False,
            "enable_progress_bar": False,
            "enable_model_summary": False,
            "default_root_dir": "artifacts",
            "callbacks": [EarlyStopping(monitor="val_loss", patience=patience)],
        },
    )
    return estimator.train(training_data=train_ds, validation_data=val_ds)


def rolling_forecast(predictor, panel, first_sale, items, origins, horizon, item_index, num_samples):
    # в каждой точке история заканчивается за день до origin
    parts = []
    for origin in origins:
        origin = pd.Timestamp(origin)
        history = make_dataset(panel, first_sale, items, origin - pd.Timedelta(days=1), item_index)
        forecasts = list(predictor.predict(history, num_samples=num_samples))
        dates = pd.date_range(origin, periods=horizon, freq="D")
        q = np.stack([np.quantile(f.samples, [0.1, 0.5, 0.9], axis=0) for f in forecasts])  # товары x квантили x дни
        q = np.clip(q, 0, None)
        parts.append(pd.DataFrame({
            "item_id": np.repeat(items, horizon),
            "date": np.tile(dates, len(items)),
            "origin": origin,
            "p10": q[:, 0, :].ravel(),
            "p50": q[:, 1, :].ravel(),
            "p90": q[:, 2, :].ravel(),
        }))
    out = pd.concat(parts, ignore_index=True)
    return attach_actuals(out, panel)


def attach_actuals(fc, panel):
    rows = panel.index.get_indexer(fc["date"])
    cols = panel.columns.get_indexer(fc["item_id"])
    fc = fc.copy()
    fc["y"] = panel.to_numpy()[rows, cols]
    return fc
