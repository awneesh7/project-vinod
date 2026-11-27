"""Train / score / persist. Used by the dashboard, train.py, batch_score.py and weekly_tune.py."""
import json
import joblib
import numpy as np
import pandas as pd
from . import db, evaluation as ev, explain as ex, features as F, notify
from .config import TRANSACTIONS, SCORED, ALERTS, MODEL, OUTPUT_DIR, METRICS_JSON, FEEDBACK, band
from .models import ModelSuite, SHORT, NAME_OF


def ensure_data(rows=50000):
    """Create a starter dataset automatically when the CSV is missing or empty."""
    if TRANSACTIONS.exists() and TRANSACTIONS.stat().st_size > 0:
        return
    from .generator import generate_transactions
    TRANSACTIONS.parent.mkdir(parents=True, exist_ok=True)
    print(f"No transaction dataset found. Creating {rows:,} starter rows...")
    generate_transactions(rows).to_csv(TRANSACTIONS, index=False)
    print(f"Starter data created: {TRANSACTIONS}")


def build_engine(raw, contamination=0.01):
    d = F.prepare(raw)
    B = F.fit_baselines(d)
    feat = F.transform(d, B)
    B = F.fit_scaler(feat, B)
    Z = F.model_matrix(feat, B)
    suite = ModelSuite(contamination=contamination).fit(Z)
    info = {"weights": {m: 1 / 5 for m in SHORT}}
    if "label" in raw.columns and raw["label"].sum() >= 20:       # tune ensemble weights on a 300-case labelled sample
        D = suite.depth_matrix(Z)
        eq = D.mean(1)
        rng = np.random.default_rng(21)
        pool = np.where(eq >= np.quantile(eq, .95))[0]
        lab = rng.choice(pool, min(300, len(pool)), replace=False)
        y = raw["label"].values[lab]
        if 5 <= y.sum() < len(y):
            w, ap = suite.tune_weights(D[lab], y)
            info = {"weights": w, "tuned_ap_on_300": ap}
    return {"B": B, "suite": suite, "info": info}


def score_frame(raw, eng, context=None, alert_risk=None):
    """Score any rows (a whole history, a daily batch or a handful of live transactions)."""
    d = F.prepare(raw)
    ctx = F.prepare(context) if context is not None and len(context) else None
    feat = F.transform(d, eng["B"], ctx)
    Z = F.model_matrix(feat, eng["B"])
    out = eng["suite"].predict(Z)
    res = pd.concat([feat.reset_index(drop=True), out.reset_index(drop=True)], axis=1)
    thr = float(alert_risk if alert_risk is not None else db.get_settings()["alert_risk"])
    res["anomaly_score"] = res["ensemble_score"]
    res["risk_band"] = [band(r) for r in res["risk_score"]]
    res["is_alert"] = (res["risk_score"] >= thr).astype(int)
    res["reason_code"] = ex.reason_codes(res)
    res["date"] = res["timestamp"].dt.strftime("%Y-%m-%d")
    return res


def load_engine():
    return joblib.load(MODEL)


def run_pipeline(contamination=0.01, notify_email=True, user="system"):
    """Full daily batch: fit baselines + models, score everything, write outputs, sync alert cases, log accuracy."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    db.init_db()
    ensure_data()
    raw = pd.read_csv(TRANSACTIONS)
    if raw.empty:
        raise ValueError("transactions.csv is empty. Delete it and restart to regenerate sample data.")
    settings = db.get_settings()
    eng = build_engine(raw, contamination)
    scored = score_frame(raw, eng, alert_risk=settings["alert_risk"])
    scored.to_csv(SCORED, index=False)
    alerts = scored[scored["is_alert"] == 1].sort_values("risk_score", ascending=False)
    alerts.to_csv(ALERTS, index=False)
    joblib.dump(eng, MODEL)

    metrics = evaluation_report(scored, eng)
    new_ids = db.sync_alerts(alerts.rename(columns={"amount": "amount"}).assign(amount=alerts["amount"]), source="batch")
    db.log_metrics({"rows": len(scored), "alerts": int(scored["is_alert"].sum()), "precision_top1": metrics.get("precision_at_top_1_percent"),
                    "recall": metrics.get("alert_recall"), "auc": metrics.get("auc"), "avg_precision": metrics.get("avg_precision"),
                    "max_psi": metrics.get("max_psi")})
    if notify_email and new_ids:
        notify.notify_new_alerts(alerts[alerts["transaction_id"].isin(new_ids)], user=user, force=True)
    db.audit(user, "batch_scoring", f"{len(scored)} rows, {int(scored['is_alert'].sum())} alerts, {len(new_ids)} new cases")
    return scored, metrics, float(settings["alert_risk"])


def evaluation_report(scored, eng):
    m = {"rows": int(len(scored)), "alerts": int(scored["is_alert"].sum()), "weights": eng["info"]["weights"],
         "label_available": "label" in scored.columns}
    drift = ev.drift_table(scored, F.FEATURE_COLUMNS + ["risk_score"])
    m["drift"] = drift.round(4).to_dict("records"); m["max_psi"] = float(drift["psi"].max())
    if "label" in scored.columns:
        y = scored["label"].values
        p, k = ev.precision_at_top_k(y, scored["ensemble_score"].values, .01)
        m.update(precision_at_top_1_percent=p, top_1_percent_cases=k, auc=ev.safe_auc(y, scored["ensemble_score"].values),
                 avg_precision=float(__import__("sklearn.metrics", fromlist=["x"]).average_precision_score(y, scored["ensemble_score"].values)),
                 alert_recall=ev.alert_metrics(y, scored["is_alert"])["recall"], alert_metrics=ev.alert_metrics(y, scored["is_alert"]),
                 models=ev.model_table(scored, y).round(4).to_dict("records"), sample300=ev.evaluate_labeled_cases(scored))
    else:
        m["precision_at_top_1_percent"] = float("nan")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_JSON.write_text(json.dumps(m, indent=1, default=float), encoding="utf-8")
    return m


def load_metrics():
    try:
        return json.loads(METRICS_JSON.read_text(encoding="utf-8"))
    except Exception:
        return {}


def append_feedback(txn, decision, reviewer):
    rec = pd.DataFrame([{"transaction_id": txn, "decision": decision, "reviewer": reviewer, "reviewed_at": pd.Timestamp.now().isoformat()}])
    FEEDBACK.parent.mkdir(exist_ok=True)
    rec.to_csv(FEEDBACK, mode="a", header=not FEEDBACK.exists(), index=False)


def retune_threshold(user="system"):
    """Weekly loop: use reviewers' True/False decisions to re-tune the alert risk threshold (Rs net benefit).
    Only reviewed alerts exist, so the threshold can be raised (fewer false alarms) but never lowered below the current one."""
    s = db.get_settings(); a = db.alerts_df()
    a = a[a["status"].isin(["Resolved - True Fraud", "Resolved - False Positive"])]
    if len(a) < 30:
        return {"changed": False, "message": f"Only {len(a)} reviewed alerts; need at least 30."}
    y = (a["status"] == "Resolved - True Fraud").astype(int).values; r = a["risk"].values
    cur = float(s["alert_risk"]); best = (cur, -1e18)
    for t in np.arange(cur, min(cur + 25, 96), 1.0):
        sel = r >= t
        net = (y[sel] * s["loss_per_fraud"] - s["review_cost"]).sum()
        if net > best[1] + 1e-9:
            best = (float(t), float(net))
    new = min(best[0], cur + 10)                               # never move more than 10 points per week
    prec = float(y.mean())
    db.save_settings({"alert_risk": new})
    db.audit(user, "weekly_retune", f"alert_risk {cur:.1f} -> {new:.1f}; reviewed={len(a)}, precision={prec:.1%}")
    return {"changed": new != cur, "old": cur, "new": new, "reviewed": int(len(a)), "precision": prec,
            "message": f"Alert threshold {cur:.0f} -> {new:.0f} from {len(a)} reviewed alerts (precision {prec:.0%})."}


def reapply_threshold(thr, user="system"):
    """Apply a new alert threshold to already-scored data (no retraining)."""
    from .config import ALERTS as ALERTS_CSV
    df = pd.read_csv(SCORED, parse_dates=["timestamp"])
    df["reason_code"] = df["reason_code"].fillna("")
    df["is_alert"] = (df["risk_score"] >= float(thr)).astype(int)
    df["reason_code"] = ex.reason_codes(df)
    df.to_csv(SCORED, index=False)
    al = df[df["is_alert"] == 1].sort_values("risk_score", ascending=False)
    al.to_csv(ALERTS_CSV, index=False)
    ids = db.sync_alerts(al, source="batch")
    db.audit(user, "reapply_threshold", f"threshold={thr}, alerts={len(al)}, new cases={len(ids)}")
    return len(al), len(ids)
