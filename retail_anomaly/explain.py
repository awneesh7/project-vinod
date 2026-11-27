"""Explainable AI: reason codes + plain-language text in English and Hinglish."""
import numpy as np
import pandas as pd
from .features import FEATURE_COLUMNS, FRIENDLY

# code -> (English template, Hinglish template)
TEXT = {
    "PEER_AMOUNT_HIGH": ("Bill value Rs {amt:,.0f} is {x:.1f}x the usual Rs {med:,.0f} for {cat} at {store}.",
                         "Bill Rs {amt:,.0f} hai, jo {store} ke {cat} ke normal Rs {med:,.0f} se {x:.1f} guna zyada hai."),
    "CUSTOMER_SPEND_SPIKE": ("This customer spent {r:.1f}x their normal amount (usual about Rs {cmed:,.0f}).",
                             "Is customer ne apne normal kharch (lagbhag Rs {cmed:,.0f}) se {r:.1f} guna zyada kharch kiya."),
    "HIGH_QUANTITY": ("Quantity of {q:.0f} items is far above the normal 1-5 per line.",
                      "{q:.0f} items ki quantity normal (1-5) se bahut zyada hai."),
    "NIGHT_TRANSACTION": ("Sale at {h:02d}:00, outside normal store hours (08:00-23:00).",
                          "Sale raat {h:02d}:00 baje hui, jab store normally band rehta hai."),
    "RARE_COMBINATION": ("Paying by {pay} for {cat} is a very uncommon combination.",
                         "{cat} ke liye {pay} se payment bahut kam dekha jaata hai."),
    "RAPID_REPEAT_PURCHASES": ("Same customer made {v:.0f} other purchases in the last hour.",
                               "Isi customer ne pichhle 1 ghante me {v:.0f} aur purchases kiye."),
    "GUEST_HIGH_VALUE": ("Guest checkout (no customer ID) with an unusually high bill, so there is no history to verify.",
                         "Guest checkout (customer ID nahi) aur bill bahut zyada, isliye history se verify nahi ho sakta."),
    "MODEL_CONSENSUS": ("{n} of 5 AI models independently rate this transaction as highly unusual.",
                        "5 me se {n} AI models is transaction ko bahut unusual maante hain."),
    "COMBINED_MODEL_SCORE_HIGH": ("The combined AI score is high even though no single rule stands out.",
                                  "Koi ek rule nahi, lekin combined AI score high hai."),
}


def reason_masks(f):
    n = f["velocity_1h"].values
    return [
        ("PEER_AMOUNT_HIGH", f["peer_amount_robust_z"].values >= 4),
        ("CUSTOMER_SPEND_SPIKE", (f["customer_amount_ratio"].values >= 4) & (f["is_guest"].values == 0)),
        ("HIGH_QUANTITY", f["quantity"].values >= 10),
        ("NIGHT_TRANSACTION", (f["hour"].values < 7) | (f["hour"].values >= 23)),
        ("RARE_COMBINATION", f["rare_category_payment"].values == 1),
        ("RAPID_REPEAT_PURCHASES", n >= 2),
        ("GUEST_HIGH_VALUE", (f["is_guest"].values == 1) & (f["peer_amount_robust_z"].values >= 3)),
    ]


def reason_codes(f):
    """Vectorised reason codes; every alert gets at least one (fallback = model consensus / combined score)."""
    parts = [np.where(m, c, "") for c, m in reason_masks(f)]
    codes = ["|".join(x for x in tup if x) for tup in zip(*parts)]
    codes = pd.Series(codes, index=f.index)
    if "is_alert" in f:
        empty = (codes == "") & (f["is_alert"].values == 1)
        fallback = np.where(f["models_flagged"].values >= 2, "MODEL_CONSENSUS", "COMBINED_MODEL_SCORE_HIGH")
        codes[empty] = pd.Series(fallback, index=f.index)[empty]
    return codes


def explain_row(row, lang="en"):
    """Return [{'code','text'}] for one scored transaction (row = Series/dict)."""
    i = 1 if str(lang).lower().startswith(("h", "hi")) else 0
    code = row.get("reason_code", "")
    code = "" if code is None or (not isinstance(code, str) and pd.isna(code)) else str(code)
    codes = [c for c in code.split("|") if c]
    if not codes:
        if not row.get("is_alert", 0):
            return []                                    # nothing unusual to explain for a normal transaction
        codes = ["MODEL_CONSENSUS" if row.get("models_flagged", 0) >= 2 else "COMBINED_MODEL_SCORE_HIGH"]
    ctx = dict(amt=float(row.get("amount_net_est", row.get("amount", 0))), med=float(row.get("peer_median", 0)) or 1.0,
               cat=row.get("category", "?"), store=row.get("store_id", "?"), r=float(row.get("customer_amount_ratio", 1)),
               cmed=float(row.get("cust_median", 0)), q=float(row.get("quantity", 1)), h=int(row.get("hour", 0)),
               pay=row.get("payment_method", "?"), v=float(row.get("velocity_1h", 0)), n=int(row.get("models_flagged", 0)))
    ctx["x"] = ctx["amt"] / max(ctx["med"], 1.0)
    out = []
    for c in codes:
        tpl = TEXT.get(c)
        out.append({"code": c, "text": tpl[i].format(**ctx) if tpl else c})
    return out


def contributions(row, B, top=7):
    """Which features pushed this transaction away from normal (robust z-score of each feature)."""
    x = np.array([float(row[c]) for c in FEATURE_COLUMNS])
    z = np.clip((x - B["f_med"]) / B["f_scale"], -20, 20)
    df = pd.DataFrame({"feature": [FRIENDLY[c] for c in FEATURE_COLUMNS], "deviation": np.abs(z), "value": x})
    return df.sort_values("deviation", ascending=False).head(top)
