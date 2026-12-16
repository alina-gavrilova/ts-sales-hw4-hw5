"""Загрузка Online Retail, очистка и сборка панели дневных рядов."""
import io
import re
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

# обычный товарный код: 5 цифр и, возможно, буквы (85123A)
PRODUCT_CODE = re.compile(r"^\d{5}[A-Z]{0,2}$")
USE_COLS = ["InvoiceNo", "StockCode", "InvoiceDate", "Quantity", "UnitPrice", "CustomerID"]


def download_raw(raw_path, url):
    raw_path = Path(raw_path)
    if raw_path.exists():
        return raw_path
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    print("скачиваю", url)
    blob = urllib.request.urlopen(url).read()
    with zipfile.ZipFile(io.BytesIO(blob)) as zf:
        name = [n for n in zf.namelist() if n.lower().endswith(".xlsx")][0]
        raw_path.write_bytes(zf.read(name))
    return raw_path


def load_transactions(raw_path, cache_dir="data/interim"):
    # xlsx читается около 30 секунд, поэтому после первого раза храним pickle
    cache = Path(cache_dir) / "transactions.pkl"
    if cache.exists():
        return pd.read_pickle(cache)
    df = pd.read_excel(raw_path, usecols=USE_COLS, dtype={"InvoiceNo": str, "StockCode": str})
    df["StockCode"] = df["StockCode"].str.strip().str.upper()
    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_pickle(cache)
    return df


def clean_transactions(df, last_day):
    """Возвращает очищенные продажи и таблицу с числом строк после каждого шага."""
    log = [("исходные строки", len(df))]

    def step(name, d):
        log.append((name, len(d)))
        return d

    df = step("без полных дубликатов", df.drop_duplicates())

    is_cancel = df["InvoiceNo"].str.startswith("C") | (df["Quantity"] < 0)
    cancels = df[is_cancel & df["CustomerID"].notna() & (df["Quantity"] < 0)]
    sales = df[~is_cancel]
    sales = step("без возвратов и отмен", sales[sales["Quantity"] > 0])
    sales = step("без строк с ценой <= 0", sales[sales["UnitPrice"] > 0])
    sales = step("только товарные StockCode", sales[sales["StockCode"].str.match(PRODUCT_CODE)])

    # продажи, которые тот же клиент потом отменил на то же количество (до 30 дней):
    # в данных они остаются положительными строками и дают ложные всплески
    sales = sales.sort_values("InvoiceDate").reset_index(drop=True)
    sales["sale_id"] = sales.index
    c = cancels.assign(Quantity=-cancels["Quantity"]).sort_values("InvoiceDate")
    matched = pd.merge_asof(
        c[["InvoiceDate", "CustomerID", "StockCode", "Quantity"]],
        sales[["InvoiceDate", "CustomerID", "StockCode", "Quantity", "sale_id"]],
        on="InvoiceDate", by=["CustomerID", "StockCode", "Quantity"],
        direction="backward", tolerance=pd.Timedelta(days=30),
    )
    sales = step("без продаж, отменённых тем же клиентом",
                 sales[~sales["sale_id"].isin(matched["sale_id"].dropna())])

    # 9 декабря 2011 в выгрузке неполный (обрывается в 12:50)
    sales = step(f"только дни до {last_day}",
                 sales[sales["InvoiceDate"] < pd.Timestamp(last_day) + pd.Timedelta(days=1)])
    return sales.drop(columns="sale_id"), pd.DataFrame(log, columns=["шаг", "строк осталось"])


def build_panel(sales, last_day):
    """Таблица дни x товары, значение - сумма Quantity за день (0, если продаж не было)."""
    sales = sales.assign(date=sales["InvoiceDate"].dt.normalize())
    daily = sales.groupby(["date", "StockCode"])["Quantity"].sum().unstack("StockCode")
    days = pd.date_range(daily.index.min(), pd.Timestamp(last_day), freq="D")
    return daily.reindex(days).fillna(0.0).astype("float32")


def first_sale_dates(panel):
    return panel.gt(0).idxmax()


def split_panel(panel, train_end, val_end):
    train_end, val_end = pd.Timestamp(train_end), pd.Timestamp(val_end)
    one_day = pd.Timedelta(days=1)
    return panel.loc[:train_end], panel.loc[train_end + one_day:val_end], panel.loc[val_end + one_day:]


def train_stats(train, first_sale):
    """Статистики по train, считаются с первой продажи товара."""
    rows = {}
    for item in train.columns:
        s = train.loc[first_sale[item]:, item]
        rows[item] = {
            "length": len(s),
            "active_days": int((s > 0).sum()),
            "active_share": float((s > 0).mean()),
            "mean_demand": float(s.mean()),
            "total": float(s.sum()),
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def make_groups(stats, bounds, names=("sparse", "intermittent", "regular")):
    return pd.cut(stats["active_share"], [-np.inf, bounds[0], bounds[1], np.inf],
                  labels=list(names), right=False).astype(str)
