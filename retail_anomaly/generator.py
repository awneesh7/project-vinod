"""Synthetic Delhi supermarket transactions (batch history + live stream)."""
import numpy as np
import pandas as pd
from datetime import timedelta
from .config import STORES

CATEGORIES = ["Grocery", "Dairy", "Electronics", "Personal Care", "Home", "Clothing", "Fresh Food"]
CAT_P = np.array([.28, .16, .10, .14, .12, .08, .12])
CAT_PRICE = np.array([.6, .5, 6.0, 1.0, 1.4, 2.0, .5])          # typical price level per category
PAYMENTS = ["UPI", "Card", "Cash", "Wallet", "NetBanking", "GiftCard"]
PAY_P = np.array([.42, .26, .18, .08, .04, .02])
STORE_IDS = list(STORES)
STORE_P = np.array([.24, .22, .18, .20, .16])
HOURS = np.arange(8, 23)
HOUR_P = np.array([2, 4, 6, 6, 6, 5, 4, 4, 5, 7, 9, 9, 8, 5, 3], float)
HOUR_P /= HOUR_P.sum()
ANOMALY_TYPES = ["spend_spike", "qty_spike", "night_cash", "rare_combo", "guest_high_value", "velocity_burst"]
ANOMALY_P = [.25, .20, .15, .15, .15, .10]
COLUMNS = ["transaction_id", "timestamp", "customer_id", "store_id", "category_raw", "quantity",
           "unit_price_raw", "gst_rate", "gst_inclusive_flag", "amount", "payment_method", "label", "anomaly_type"]


def _make(n, rng, ts, customer_ids, anomaly_rate):
    """Build n transactions at timestamps ts (DatetimeIndex). Returns a DataFrame without ids."""
    ci = rng.choice(len(CATEGORIES), n, p=CAT_P)
    cust = rng.choice(customer_ids, n).astype(object)
    cust[rng.random(n) < .12] = None                                   # guest checkouts
    cat = np.array(CATEGORIES, dtype=object)[ci]
    r1 = rng.random(n) < .08                                           # category labels renamed (twice)
    cat[r1] = [str(x).upper() + "_OLD" for x in cat[r1]]
    r2 = rng.random(n) < .05
    cat[r2] = ["LEGACY-" + str(x) for x in cat[r2]]
    qty = rng.choice([1, 2, 3, 4, 5], n, p=[.45, .27, .15, .08, .05]).astype(int)
    unit = (rng.lognormal(3.6, .7, n) * CAT_PRICE[ci]).clip(15, 25000)
    gst = rng.choice([0, 5, 12, 18, 28], n, p=[.05, .18, .25, .42, .10])
    incl = rng.random(n) < .5                                          # True: amount is GST-inclusive
    pay = np.array(PAYMENTS, dtype=object)[rng.choice(len(PAYMENTS), n, p=PAY_P)]
    pay[(ci == 2) & (pay == "GiftCard")] = "UPI"                       # gift cards never used on electronics normally
    store = np.array(STORE_IDS, dtype=object)[rng.choice(len(STORE_IDS), n, p=STORE_P)]
    net = qty * unit
    tsv = ts.values.astype("datetime64[s]").copy()

    atype = np.array([""] * n, dtype=object)
    y = rng.random(n) < anomaly_rate
    idx = np.flatnonzero(y)
    if len(idx):
        t = rng.choice(ANOMALY_TYPES, len(idx), p=ANOMALY_P)
        atype[idx] = t
        i = idx[t == "spend_spike"]
        net[i] *= rng.uniform(4, 14, len(i))
        i = idx[t == "qty_spike"]
        qty[i] = rng.integers(15, 45, len(i)); net[i] = qty[i] * unit[i]
        i = idx[t == "night_cash"]
        hrs = rng.integers(1, 5, len(i)); mins = rng.integers(0, 60, len(i))
        day0 = tsv[i].astype("datetime64[D]").astype("datetime64[s]")
        tsv[i] = day0 + (hrs * 3600 + mins * 60).astype("timedelta64[s]")
        pay[i] = "Cash"; net[i] *= rng.uniform(2, 5, len(i))
        i = idx[t == "rare_combo"]
        cat[i] = "Electronics"; pay[i] = "GiftCard"; qty[i] = rng.integers(2, 6, len(i))
        net[i] = qty[i] * rng.lognormal(3.6, .7, len(i)) * CAT_PRICE[2]
        i = idx[t == "guest_high_value"]
        cust[i] = None; net[i] *= rng.uniform(5, 12, len(i))
        i = idx[t == "velocity_burst"]
        for k in range(0, len(i), 3):                                   # same customer, 3 purchases within minutes
            g = i[k:k + 3]
            cust[g] = rng.choice(customer_ids)
            store[g] = store[g[0]]
            tsv[g] = tsv[g[0]] + (np.sort(rng.integers(0, 9, len(g))) * 60).astype("timedelta64[s]")
            net[g] *= rng.uniform(2, 4, len(g))
    amount = np.where(incl, net * (1 + gst / 100), net)
    return pd.DataFrame({
        "timestamp": pd.to_datetime(tsv), "customer_id": cust, "store_id": store, "category_raw": cat,
        "quantity": qty, "unit_price_raw": unit.round(2), "gst_rate": gst, "gst_inclusive_flag": incl,
        "amount": amount.round(2), "payment_method": pay, "label": y.astype(int), "anomaly_type": atype})


def generate_transactions(n=100_000, seed=42, start="2026-08-15", days=90, anomaly_rate=.012):
    rng = np.random.default_rng(seed)
    customers_n = max(1500, n // 35)
    customer_ids = np.array([f"C{i:06d}" for i in range(customers_n)], dtype=object)
    secs = (rng.integers(0, days, n) * 86400 + rng.choice(HOURS, n, p=HOUR_P) * 3600
            + rng.integers(0, 3600, n))
    ts = pd.Timestamp(start) + pd.to_timedelta(secs, unit="s")
    df = _make(n, rng, ts, customer_ids, anomaly_rate)
    df = df.sort_values("timestamp").reset_index(drop=True)
    df.insert(0, "transaction_id", [f"T{i:09d}" for i in range(len(df))])
    df["timestamp"] = df["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")
    return df[COLUMNS]


def generate_live_batch(n, rng, customer_ids, sim_time, anomaly_rate, start_id):
    """Simulated live POS stream. sim_time is the simulated clock (store hours only)."""
    t = sim_time
    stamps = []
    for inc in rng.integers(8, 70, n):
        t = t + timedelta(seconds=int(inc))
        if t.hour >= 23:
            t = (t + timedelta(days=1)).replace(hour=8, minute=0, second=0)
        stamps.append(t)
    df = _make(n, rng, pd.DatetimeIndex(stamps), customer_ids, anomaly_rate)
    df.insert(0, "transaction_id", [f"L{i:09d}" for i in range(start_id, start_id + n)])
    df["timestamp"] = df["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")
    return df[COLUMNS], t
