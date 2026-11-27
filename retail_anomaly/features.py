"""Feature engineering. Baselines are FIT once on history, then applied to any batch or single live transaction."""
import numpy as np
import pandas as pd

CATEGORY_MAP = {"GROCERY": "Grocery", "DAIRY": "Dairy", "ELECTRONICS": "Electronics",
                "PERSONAL CARE": "Personal Care", "HOME": "Home", "CLOTHING": "Clothing", "FRESH FOOD": "Fresh Food"}
FEATURE_COLUMNS = ["amount_log", "amount_per_item_log", "quantity", "hour", "is_weekend", "is_guest",
                   "peer_amount_robust_z", "customer_amount_ratio", "category_payment_rarity",
                   "rare_category_payment", "hour_rarity", "velocity_1h"]
FLOOR = {"amount_log": .3, "amount_per_item_log": .3, "quantity": 1, "hour": 2, "is_weekend": 1, "is_guest": 1,
         "peer_amount_robust_z": 1, "customer_amount_ratio": .5, "category_payment_rarity": .5,
         "rare_category_payment": 1, "hour_rarity": .3, "velocity_1h": 1}
FRIENDLY = {"amount_log": "Transaction value", "amount_per_item_log": "Price per item", "quantity": "Quantity",
            "hour": "Time of day", "is_weekend": "Weekend", "is_guest": "Guest checkout",
            "peer_amount_robust_z": "Value vs store/category peers", "customer_amount_ratio": "Value vs customer's usual",
            "category_payment_rarity": "Unusual category + payment", "rare_category_payment": "Rare category/payment",
            "hour_rarity": "Unusual hour", "velocity_1h": "Purchases in last hour"}


def normalize_category(s):
    """Old names (CATEGORY_OLD) and legacy prefixes (LEGACY-CATEGORY) map back to the current name."""
    u = s.fillna("Unknown").astype(str).str.upper().str.strip()
    u = u.str.replace(r"^LEGACY-", "", regex=True).str.replace(r"_OLD$", "", regex=True)
    return u.map(CATEGORY_MAP).fillna("Rare/Unknown")


def prepare(df):
    """Clean raw rows: parse time, unify categories, put amounts on an ex-GST basis."""
    d = df.copy().reset_index(drop=True)
    d["timestamp"] = pd.to_datetime(d["timestamp"], errors="coerce")
    if d["timestamp"].isna().any():
        d["timestamp"] = d["timestamp"].fillna(d["timestamp"].min() if d["timestamp"].notna().any() else pd.Timestamp("2026-01-01"))
    d["category"] = normalize_category(d["category_raw"])
    gst = pd.to_numeric(d["gst_rate"], errors="coerce").fillna(0).astype(float)
    incl = d["gst_inclusive_flag"].astype(str).str.lower().isin(["true", "1", "1.0"])
    amt = pd.to_numeric(d["amount"], errors="coerce").fillna(0).astype(float)
    d["amount"] = amt
    d["amount_net_est"] = np.where(incl, amt / (1 + gst / 100), amt)
    d["quantity"] = pd.to_numeric(d["quantity"], errors="coerce").fillna(1).clip(lower=1)
    d["hour"] = d["timestamp"].dt.hour.astype(int)
    d["is_weekend"] = (d["timestamp"].dt.dayofweek >= 5).astype(int)
    d["is_guest"] = d["customer_id"].isna().astype(int)
    d["amount_per_item"] = d["amount_net_est"] / d["quantity"]
    d["payment_method"] = d["payment_method"].fillna("Unknown").astype(str)
    d["store_id"] = d["store_id"].fillna("UNKNOWN").astype(str)
    return d


def fit_baselines(d):
    B = {}
    la = np.log1p(d["amount_net_est"].clip(lower=0))
    tmp = pd.DataFrame({"c": d["category"].values, "s": d["store_id"].values, "la": la.values})
    g = tmp.groupby(["c", "s"])["la"]
    tmp["dev"] = (tmp["la"] - g.transform("median")).abs()
    peer = pd.DataFrame({"med": g.median(), "mad": tmp.groupby(["c", "s"])["dev"].median()})
    B["peer"] = peer
    gc = tmp.groupby("c")["la"]
    tmp["devc"] = (tmp["la"] - gc.transform("median")).abs()
    B["cat_peer"] = pd.DataFrame({"med": gc.median(), "mad": tmp.groupby("c")["devc"].median()})
    B["glob_med"] = float(la.median())
    B["glob_mad"] = float((la - la.median()).abs().median())
    known = d["customer_id"].notna().values
    cs = pd.Series(la.values[known]).groupby(d["customer_id"].values[known])
    cn = cs.size()
    B["cust_med"] = cs.median()[cn >= 3]
    B["cust_ids"] = np.array(sorted(d["customer_id"].dropna().unique()), dtype=object)
    B["guest_med"] = float(np.median(la.values[~known])) if (~known).any() else B["glob_med"]
    hc = np.bincount(d["hour"].values, minlength=24) + 1
    B["hour_freq"] = hc / hc.sum()
    pair = d["category"] + "|" + d["payment_method"]
    B["pair_freq"] = pair.value_counts(normalize=True)
    B["n_train"] = int(len(d))
    return B


def velocity_1h(cust, ts):
    """Number of earlier purchases by the same customer in the previous hour (guests -> 0)."""
    codes, _ = pd.factorize(pd.Series(cust))
    sec = ts.values.astype("datetime64[s]").astype("int64")
    key = codes.astype("int64") * 10 ** 10 + sec
    valid = codes >= 0
    ks = np.sort(key[valid])
    hi = np.searchsorted(ks, key, side="right")
    lo = np.searchsorted(ks, key - 3600, side="left")
    return np.where(valid, np.maximum(hi - lo - 1, 0), 0)


def transform(d, B, context=None):
    """d: prepared rows. context: optional prepared recent rows (used only for the velocity feature)."""
    f = d.copy()
    la = np.log1p(f["amount_net_est"].clip(lower=0))
    f["amount_log"] = la
    f["amount_per_item_log"] = np.log1p(f["amount_per_item"].clip(lower=0))
    idx = pd.MultiIndex.from_arrays([f["category"].values, f["store_id"].values])
    pm = B["peer"].reindex(idx)
    cm = B["cat_peer"].reindex(f["category"].values)
    med = pm["med"].values.copy(); mad = pm["mad"].values.copy()
    miss = np.isnan(med)
    med[miss] = cm["med"].values[miss]; mad[miss] = cm["mad"].values[miss]
    med = np.where(np.isnan(med), B["glob_med"], med); mad = np.where(np.isnan(mad), B["glob_mad"], mad)
    scale = np.maximum(1.4826 * mad, .25)
    f["peer_amount_robust_z"] = np.clip((la.values - med) / scale, 0, 30)
    f["peer_median"] = np.expm1(med)
    base = f["customer_id"].map(B["cust_med"]).astype(float).values
    base = np.where(f["is_guest"].values == 1, B["guest_med"], np.where(np.isnan(base), B["glob_med"], base))
    f["customer_amount_ratio"] = np.exp(np.clip(la.values - base, -5, 3.9))
    f["cust_median"] = np.expm1(base)
    f["hour_rarity"] = -np.log10(B["hour_freq"][f["hour"].values])
    pair = f["category"] + "|" + f["payment_method"]
    fr = pair.map(B["pair_freq"]).astype(float).fillna(1e-6).clip(lower=1e-6)
    f["category_payment_rarity"] = -np.log10(fr.values)
    f["rare_category_payment"] = ((f["category_payment_rarity"] >= 2.5) | (f["category"] == "Rare/Unknown")).astype(int)
    if context is not None and len(context):
        allc = pd.concat([context[["customer_id", "timestamp"]], f[["customer_id", "timestamp"]]], ignore_index=True)
        f["velocity_1h"] = velocity_1h(allc["customer_id"].values, allc["timestamp"])[-len(f):]
    else:
        f["velocity_1h"] = velocity_1h(f["customer_id"].values, f["timestamp"])
    return f


def fit_scaler(feat, B):
    X = feat[FEATURE_COLUMNS].values.astype(float)
    B["f_med"] = np.median(X, 0)
    B["f_scale"] = np.maximum(1.4826 * np.median(np.abs(X - B["f_med"]), 0), [FLOOR[c] for c in FEATURE_COLUMNS])
    return B


def model_matrix(feat, B):
    X = feat[FEATURE_COLUMNS].values.astype(float)
    return np.clip((X - B["f_med"]) / B["f_scale"], -20, 20)
