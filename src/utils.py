import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def pick_examples(groups, eval_items, train_stats, panel, test_start):
    # typical: объём в train ближе всего к медиане группы;
    # spike: максимум в test сильнее всего превышает средний спрос в дни с продажами
    typical, spike = {}, {}
    test = panel.loc[test_start:]
    for g in ["regular", "intermittent", "sparse"]:
        ids = [i for i in eval_items if groups[i] == g]
        total = train_stats.loc[ids, "total"]
        typical[g] = (total - total.median()).abs().idxmin()
        active_mean = train_stats.loc[ids, "total"] / train_stats.loc[ids, "active_days"]
        ratio = test[ids].max() / active_mean
        spike[g] = ratio.idxmax()
    return typical, spike


def plot_item(ax, panel, item, forecast, test_start, title, history_days=60):
    start = pd.Timestamp(test_start) - pd.Timedelta(days=history_days)
    hist = panel.loc[start:pd.Timestamp(test_start) - pd.Timedelta(days=1), item]
    f = forecast[forecast["item_id"] == item].sort_values("date")
    ax.plot(hist.index, hist.values, color="tab:blue", lw=1, label="история")
    ax.plot(f["date"], f["y"], color="black", lw=1, marker="o", ms=2.5, label="факт")
    # каждое окно считалось от своего origin, рисуем по отдельности
    for k, (_, w) in enumerate(f.groupby("origin")):
        ax.fill_between(w["date"], w["p10"], w["p90"], color="tab:orange", alpha=0.3,
                        label="P10-P90" if k == 0 else None)
        ax.plot(w["date"], w["p50"], color="tab:red", lw=1.3, label="P50" if k == 0 else None)
    ax.set_title(title, fontsize=9)
    ax.tick_params(axis="x", rotation=30, labelsize=7)
    ax.grid(alpha=0.25)


def plot_examples(panel, forecasts, items_by_group, test_start, suptitle):
    names = list(forecasts)
    fig, axes = plt.subplots(len(names), 3, figsize=(16, 3.6 * len(names)), sharex="col")
    for j, g in enumerate(["regular", "intermittent", "sparse"]):
        item = items_by_group[g]
        for i, name in enumerate(names):
            plot_item(axes[i, j], panel, item, forecasts[name], test_start, f"{name}: {g}, товар {item}")
    axes[0, 0].legend(fontsize=7, loc="upper left")
    fig.suptitle(suptitle)
    fig.tight_layout()
    return fig


def plot_component_rows(panel, res, rows, history_days=42):
    """rows: список (item, [origin1, origin2], подпись). Для каждой пары (товар, origin) два графика:
    история, факт и итоговый прогноз; рядом вклады level / trend / seasonality на горизонте."""
    fig, axes = plt.subplots(len(rows), 4, figsize=(19, 3.3 * len(rows)))
    axes = np.atleast_2d(axes)
    for r, (item, origins, label) in enumerate(rows):
        for j, origin in enumerate(origins):
            origin = pd.Timestamp(origin)
            f = res[(res["item_id"] == item) & (res["origin"] == origin)].sort_values("date")
            hist = panel.loc[origin - pd.Timedelta(days=history_days):origin - pd.Timedelta(days=1), item]
            ax, bx = axes[r, 2 * j], axes[r, 2 * j + 1]
            ax.plot(hist.index, hist.values, color="tab:blue", lw=1, label="история")
            ax.plot(f["date"], f["y"], color="black", marker="o", ms=3, lw=1, label="факт")
            ax.plot(f["date"], f["yhat"].clip(lower=0), color="tab:red", lw=1.5, label="прогноз")
            ax.axvline(origin, color="gray", ls=":")
            ax.set_title(f"{label}, товар {item}, origin {origin.date()}", fontsize=8)
            for name, color in [("level", "tab:green"), ("trend", "tab:orange"), ("seasonality", "tab:purple")]:
                bx.plot(f["date"], f[name], color=color, lw=1.3, label=name)
            bx.plot(f["date"], f["yhat"], color="tab:red", lw=1.5, ls="--", label="сумма")
            bx.axhline(0, color="gray", lw=0.6)
            bx.set_title("вклады на горизонте", fontsize=8)
            for a in (ax, bx):
                a.tick_params(axis="x", rotation=30, labelsize=7)
                a.grid(alpha=0.25)
    axes[0, 0].legend(fontsize=7, loc="upper left")
    axes[0, 1].legend(fontsize=7, loc="best")
    fig.tight_layout()
    return fig
