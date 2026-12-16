"""N-BEATS из NeuralForecast: данные, обучение, прогноз и вклады компонент (ДЗ 5)."""
import numpy as np
import pandas as pd
from neuralforecast import NeuralForecast
from neuralforecast.losses.pytorch import MAE
from neuralforecast.models import NBEATS
from neuralforecast.tsdataset import TimeSeriesDataset

COMPONENTS = ["level", "trend", "seasonality"]


def item_scales(train, first_sale, items):
    """Средний дневной спрос товара в train (с первой продажи). На него делим ряд перед моделью."""
    scale = {i: float(train.loc[first_sale[i]:, i].mean()) for i in items}
    return pd.Series(scale).clip(lower=1e-3)


def long_frame(panel, first_sale, items, end, scale):
    """Формат NeuralForecast: unique_id, ds, y. Ряд идёт с первой продажи до end и делится на scale."""
    parts = []
    for item in items:
        s = panel.loc[first_sale[item]:end, item]
        parts.append(pd.DataFrame({"unique_id": item, "ds": s.index, "y": s.to_numpy() / scale[item]}))
    return pd.concat(parts, ignore_index=True)


def build_model(p, horizon, seed, scaler_type="identity"):
    n_stacks = 2   # trend и seasonality
    return NBEATS(
        h=horizon,
        input_size=p["input_size"],
        stack_types=["trend", "seasonality"],
        n_blocks=[p["n_blocks"]] * n_stacks,
        mlp_units=[[p["hidden"], p["hidden"]]] * n_stacks,
        n_basis=p["n_basis"],
        n_harmonics=p["n_harmonics"],
        loss=MAE(),
        scaler_type=scaler_type,         # по умолчанию масштаб делаем сами, см. item_scales
        max_steps=p["max_steps"],
        learning_rate=p["lr"],
        batch_size=p["batch_size"],
        windows_batch_size=p["windows_batch_size"],
        val_check_steps=p["val_check_steps"],
        early_stop_patience_steps=p["patience"],
        start_padding_enabled=True,      # короткие ряды дополняются нулями слева
        random_seed=seed,
        enable_progress_bar=False,
        logger=False,
        enable_checkpointing=False,
        enable_model_summary=False,
    )


def fit_nbeats(p, df, horizon, val_size, seed, scaler_type="identity"):
    nf = NeuralForecast(models=[build_model(p, horizon, seed, scaler_type)], freq="D")
    nf.fit(df=df, val_size=val_size)
    return nf


def forecast_origin(nf, panel, first_sale, items, origin, scale):
    """Точечный прогноз на horizon дней вперёд от origin. История заканчивается за день до origin."""
    last = pd.Timestamp(origin) - pd.Timedelta(days=1)
    hist = long_frame(panel, first_sale, items, last, scale)
    out = nf.predict(df=hist).reset_index(drop=True)
    col = [c for c in out.columns if c not in ("unique_id", "ds")][0]
    out = out.rename(columns={"unique_id": "item_id", "ds": "date", col: "yhat"})
    out["yhat"] = out["yhat"] * out["item_id"].map(scale).to_numpy()
    out.insert(2, "origin", pd.Timestamp(origin))
    return out


def components_origin(nf, panel, first_sale, items, origin, scale):
    """Вклады level / trend / seasonality в прогноз на horizon дней от origin, в исходных единицах.
    Прогноз модели = level + trend + seasonality, где level - последнее наблюдение ряда (Naive1).
    Вклады блоков одного стека суммируются."""
    last = pd.Timestamp(origin) - pd.Timedelta(days=1)
    hist = long_frame(panel, first_sale, items, last, scale)
    dataset, uids, *_ = TimeSeriesDataset.from_df(hist)
    parts = nf.models[0].decompose(dataset=dataset)           # серии x компоненты x горизонт
    n_blocks = (parts.shape[1] - 1) // 2
    stacks = np.stack([parts[:, 0], parts[:, 1:1 + n_blocks].sum(1), parts[:, 1 + n_blocks:].sum(1)], axis=1)
    horizon = stacks.shape[-1]
    uids = np.asarray(uids)
    k = pd.Series(scale).reindex(uids).to_numpy()[:, None, None]
    stacks = stacks * k
    dates = pd.date_range(pd.Timestamp(origin), periods=horizon, freq="D")
    df = pd.DataFrame({
        "item_id": np.repeat(uids, horizon),
        "date": np.tile(dates, len(uids)),
        "origin": pd.Timestamp(origin),
    })
    for j, name in enumerate(COMPONENTS):
        df[name] = stacks[:, j, :].ravel()
    return df


def run_candidates_nbeats(candidates, base_params, df, horizon, val_size, seed, panel, first_sale,
                          eval_items, val_origins, scale, cache_dir, use_cache=True):
    """Обучает кандидатов на train (последние val_size дней df идут в validation) и считает MAE
    на окнах validation. Обученные модели кэшируются в cache_dir."""
    import json
    import time
    from pathlib import Path

    cache_dir = Path(cache_dir)
    rows, models = [], {}
    for name, override in candidates.items():
        params = {**base_params, **override}
        folder = cache_dir / name
        meta_file = folder / "meta.json"
        if use_cache and meta_file.exists() and (folder / "model").exists():
            meta = json.loads(meta_file.read_text())
            if meta["params"] == params:
                models[name] = NeuralForecast.load(str(folder / "model"))
                rows.append({"candidate": name, "val_mae": meta["val_mae"], "train_seconds": meta["train_seconds"]})
                continue
        start = time.perf_counter()
        nf = fit_nbeats(params, df, horizon, val_size, seed)
        seconds = time.perf_counter() - start
        fc = pd.concat([forecast_origin(nf, panel, first_sale, eval_items, o, scale) for o in val_origins])
        rows_idx = panel.index.get_indexer(fc["date"])
        cols_idx = panel.columns.get_indexer(fc["item_id"])
        y = panel.to_numpy()[rows_idx, cols_idx]
        mae = float(np.mean(np.abs(y - np.clip(fc["yhat"].to_numpy(), 0, None))))
        folder.mkdir(parents=True, exist_ok=True)
        nf.save(path=str(folder / "model"), overwrite=True, save_dataset=False)
        meta_file.write_text(json.dumps({"params": params, "val_mae": mae, "train_seconds": seconds}, indent=1))
        models[name] = nf
        rows.append({"candidate": name, "val_mae": mae, "train_seconds": seconds})
    return pd.DataFrame(rows).set_index("candidate"), models


def library_scaler_gap(p, panel, first_sale, train_items, items, fit_end, origin, horizon, val_size, seed):
    """Обучает короткую модель со стандартным scaler библиотеки и сравнивает сумму вкладов decompose
    с прогнозом predict. Возвращает (максимальное расхождение, максимальный прогноз)."""
    ones = pd.Series(1.0, index=train_items)
    nf = fit_nbeats(p, long_frame(panel, first_sale, train_items, fit_end, ones), horizon, val_size, seed,
                    scaler_type="standard")
    pred = forecast_origin(nf, panel, first_sale, items, origin, ones)
    comp = components_origin(nf, panel, first_sale, items, origin, ones)
    both = pred.merge(comp, on=["item_id", "date", "origin"])
    gap = (both[COMPONENTS].sum(axis=1) - both["yhat"]).abs().max()
    return float(gap), float(both["yhat"].abs().max())
