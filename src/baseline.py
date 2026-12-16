"""Вероятностный seasonal-naive с недельной сезонностью."""
import numpy as np
import pandas as pd


def seasonal_naive_forecast(panel, first_sale, items, origins, horizon, n_weeks, season=7,
                            quantiles=(0.1, 0.5, 0.9)):
    """Квантили дня d - эмпирические квантили значений того же дня недели за последние n_weeks недель.
    Берутся только дни, известные на момент origin: для первой недели горизонта это d-7, d-14, ...,
    для второй d-14, d-21, ... Дни до первой продажи товара пропускаются."""
    sub = panel[items]
    alive = sub.index.to_numpy()[:, None] >= first_sale[items].to_numpy()[None, :]
    values = sub.to_numpy(dtype=np.float64).copy()
    values[~alive] = np.nan
    pos = {d: i for i, d in enumerate(sub.index)}

    parts = []
    for origin in origins:
        origin = pd.Timestamp(origin)
        dates = pd.date_range(origin, periods=horizon, freq="D")
        q = np.zeros((len(dates), len(quantiles), len(items)))
        for h, day in enumerate(dates):
            first_lag = h // season + 1
            idx = [pos[day] - season * (first_lag + k) for k in range(n_weeks)]
            idx = [i for i in idx if i >= 0]
            with np.errstate(all="ignore"):
                if idx:
                    qs = np.nanquantile(values[idx, :], quantiles, axis=0)
                else:
                    qs = np.full((len(quantiles), len(items)), np.nan)
            q[h] = np.nan_to_num(qs, nan=0.0)
        parts.append(pd.DataFrame({
            "item_id": np.tile(items, horizon),
            "date": np.repeat(dates, len(items)),
            "origin": origin,
            "p10": q[:, 0, :].ravel(),
            "p50": q[:, 1, :].ravel(),
            "p90": q[:, 2, :].ravel(),
        }))
    return pd.concat(parts, ignore_index=True)
