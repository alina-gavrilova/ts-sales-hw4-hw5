"""Метрики качества вероятностного прогноза."""
import numpy as np
import pandas as pd

QUANTILES = {"p10": 0.1, "p50": 0.5, "p90": 0.9}


def pinball_loss(y, pred, tau):
    diff = y - pred
    return np.mean(np.maximum(tau * diff, (tau - 1) * diff))


def metrics(df):
    y = df["y"].to_numpy()
    out = {"mae_p50": np.mean(np.abs(y - df["p50"].to_numpy()))}
    for col, tau in QUANTILES.items():
        out[f"pinball_{col}"] = pinball_loss(y, df[col].to_numpy(), tau)
    out["pinball_mean"] = np.mean([out[f"pinball_{c}"] for c in QUANTILES])
    out["coverage_p10_p90"] = np.mean((y >= df["p10"].to_numpy()) & (y <= df["p90"].to_numpy()))
    out["width_p10_p90"] = np.mean(df["p90"].to_numpy() - df["p10"].to_numpy())
    return out


def metrics_table(forecasts, groups):
    rows = []
    for name, df in forecasts.items():
        df = df.assign(group=df["item_id"].map(groups))
        rows.append({"group": "all", "model": name, "n_series": df["item_id"].nunique(), **metrics(df)})
        for g, part in df.groupby("group"):
            rows.append({"group": g, "model": name, "n_series": part["item_id"].nunique(), **metrics(part)})
    table = pd.DataFrame(rows)
    order = ["all"] + [g for g in ["regular", "intermittent", "sparse"] if g in set(table["group"])]
    table["group"] = pd.Categorical(table["group"], order, ordered=True)
    return table.sort_values(["group", "model"]).set_index(["group", "model"])


def mase_denominator(train, first_sale, items, season=7):
    """Средняя абсолютная разность y[t] - y[t-7] по train: масштаб ошибки наивного недельного прогноза."""
    out = {}
    for item in items:
        s = train.loc[first_sale[item]:, item].to_numpy()
        out[item] = np.abs(s[season:] - s[:-season]).mean()
    return pd.Series(out).clip(lower=1e-6)
