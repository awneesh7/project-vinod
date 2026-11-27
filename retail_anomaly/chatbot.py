"""AI assistant. Works offline from the scored data (English + Hinglish keywords).
If ANTHROPIC_API_KEY is set and the `anthropic` package is installed, open-ended questions go to Claude with a data summary."""
import os
import re
import pandas as pd
from . import explain as ex

SUGGESTIONS = ["How many alerts do we have?", "Which store is riskiest?", "Show top 5 critical alerts",
               "Why was transaction T000000100 flagged?", "Which category has most fraud?", "How accurate is the model?",
               "Total money at risk?", "Guest checkout alerts"]
HELP = ("I can answer questions about alerts, stores, customers, categories, payments, money at risk and model accuracy. Try:\n\n"
        + "\n".join(f"- {s}" for s in SUGGESTIONS) + "\n\nYou can also type a transaction ID (e.g. `T000000100`) or customer ID (`C000123`). "
        "Hinglish works too: *kitne alerts hain*, *sabse risky store kaun sa hai*.")


def _inr(x):
    return f"Rs {x:,.0f}"


def _has(q, *words):
    return any(w in q for w in words)


def _summary(df, metrics):
    a = df[df.is_alert == 1]
    st = a.groupby("store_id").size().sort_values(ascending=False).head(5).to_dict()
    return (f"Transactions {len(df)}, alerts {len(a)}, high-risk amount Rs {a.amount.sum():,.0f}. Alerts by store: {st}. "
            f"Top reasons: {a.reason_code.str.split('|').explode().value_counts().head(5).to_dict()}. "
            f"Model precision@1%: {metrics.get('precision_at_top_1_percent')}, AUC: {metrics.get('auc')}.")


def _claude(q, ctx, model):
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        return None
    try:
        import anthropic
        r = anthropic.Anthropic(api_key=key).messages.create(
            model=model, max_tokens=500, system="You are an assistant inside a retail fraud/anomaly dashboard. Answer briefly using only this data summary: " + ctx,
            messages=[{"role": "user", "content": q}])
        return "".join(b.text for b in r.content if getattr(b, "type", "") == "text")
    except Exception:
        return None


def answer(q, df, metrics=None, lang="en", model="claude-sonnet-5-5"):
    """Returns (markdown_text, optional DataFrame)."""
    metrics = metrics or {}
    ql = q.lower().strip()
    a = df[df.is_alert == 1]
    if not ql or _has(ql, "help", "what can you", "kya kar"):
        return HELP, None
    if re.fullmatch(r"(hi|hello|hey|namaste|hii+)[!. ]*", ql):
        return "Hello! I'm your anomaly assistant. " + HELP, None
    m = re.search(r"\b([tl]\d{9})\b", ql)
    if m:
        r = df[df.transaction_id.str.lower() == m.group(1)]
        if r.empty:
            return f"I could not find transaction `{m.group(1).upper()}` in the current data.", None
        r = r.iloc[0]
        reasons = ex.explain_row(r, "hi" if _has(ql, "kyun", "kyu", "hinglish") else lang)
        txt = (f"**{r.transaction_id}** at {r.store_id}: {_inr(r.amount)} ({r.category}, {r.payment_method}), risk **{r.risk_score:.0f}/100 ({r.risk_band})**.\n\n"
               + ("**Why it was flagged:**\n" + "\n".join(f"- {x['text']}" for x in reasons) if r.is_alert
                  else "It is below the alert threshold." + ("\n\n**Mild signals seen:**\n" + "\n".join(f"- {x['text']}" for x in reasons) if reasons else " Nothing unusual was found.")))
        return txt, None
    m = re.search(r"\b(c\d{6})\b", ql)
    if m:
        g = df[df.customer_id.astype(str).str.lower() == m.group(1)]
        if g.empty:
            return f"No transactions for `{m.group(1).upper()}`.", None
        return (f"**{m.group(1).upper()}**: {len(g)} purchases, total {_inr(g.amount.sum())}, average {_inr(g.amount.mean())}, "
                f"highest risk {g.risk_score.max():.0f}, alerts {int(g.is_alert.sum())}. Favourite category: {g.category.mode().iloc[0]}."), \
            g[g.is_alert == 1][["transaction_id", "timestamp", "store_id", "amount", "risk_score", "reason_code"]].head(10)
    for sid in df.store_id.unique():
        key = sid.lower().replace("del-", "")
        if re.search(rf"\b({re.escape(sid.lower())}|{key})\b", ql):
            g = df[df.store_id == sid]; ga = g[g.is_alert == 1]
            return (f"**{sid}**: {len(g):,} transactions, {len(ga)} alerts ({len(ga) / max(len(g), 1):.2%}), average alert risk "
                    f"{ga.risk_score.mean() if len(ga) else 0:.0f}, money at risk {_inr(ga.amount.sum())}."), \
                ga.sort_values("risk_score", ascending=False)[["transaction_id", "timestamp", "amount", "risk_score", "reason_code"]].head(8)
    if _has(ql, "accura", "precision", "recall", "auc", "model", "performance"):
        if not metrics.get("label_available"):
            return "Ground-truth labels are not available, so accuracy is estimated only from reviewer feedback (see Model Lab).", None
        am = metrics.get("alert_metrics", {})
        return (f"**Model accuracy** (labelled data): precision in top 1% = **{metrics['precision_at_top_1_percent']:.1%}**, AUC = {metrics['auc']:.3f}. "
                f"At the alert threshold: precision {am.get('precision', 0):.1%}, recall {am.get('recall', 0):.1%}, "
                f"{am.get('fp', 0)} false alarms, {am.get('fn', 0)} missed."), pd.DataFrame(metrics.get("models", []))
    if _has(ql, "store", "branch", "outlet") and _has(ql, "risk", "most", "top", "sabse", "worst", "kaun", "which", "rank"):
        t = a.groupby("store_id").agg(alerts=("transaction_id", "count"), avg_risk=("risk_score", "mean"), amount_at_risk=("amount", "sum")).sort_values("alerts", ascending=False).round(1)
        return f"**{t.index[0]}** has the most alerts ({int(t.iloc[0].alerts)}).", t.reset_index()
    if _has(ql, "categor"):
        t = a.groupby("category").agg(alerts=("transaction_id", "count"), amount_at_risk=("amount", "sum")).sort_values("alerts", ascending=False).round(0)
        return f"**{t.index[0]}** has the most alerts ({int(t.iloc[0].alerts)}).", t.reset_index()
    if _has(ql, "payment", "upi", "cash", "card", "wallet"):
        t = a.groupby("payment_method").size().sort_values(ascending=False).rename("alerts").reset_index()
        return f"Most alerts are paid by **{t.iloc[0].payment_method}** ({t.iloc[0].alerts}).", t
    if _has(ql, "guest"):
        g = a[a.is_guest == 1]
        return f"{len(g)} of {len(a)} alerts ({len(g) / max(len(a), 1):.0%}) are guest checkouts with no customer ID.", \
            g.sort_values("risk_score", ascending=False)[["transaction_id", "store_id", "amount", "risk_score", "reason_code"]].head(8)
    if _has(ql, "critical", "top", "highest", "riskiest", "worst"):
        n = int(re.search(r"\b(\d{1,2})\b", ql).group(1)) if re.search(r"\b(\d{1,2})\b", ql) else 5
        t = a.sort_values("risk_score", ascending=False).head(n)
        return f"Top {len(t)} highest-risk alerts:", t[["transaction_id", "timestamp", "store_id", "amount", "risk_score", "reason_code"]]
    if _has(ql, "reason", "why", "kyun", "common"):
        t = a.reason_code.str.split("|").explode().value_counts().rename("alerts").reset_index().rename(columns={"reason_code": "reason"})
        return "Most common reasons behind alerts:", t.head(10)
    if _has(ql, "money", "amount", "value", "paisa", "rupee", "loss"):
        return f"Total amount under alert: **{_inr(a.amount.sum())}**; critical alerts alone: {_inr(a[a.risk_band == 'Critical'].amount.sum())}.", None
    if _has(ql, "how many", "count", "number", "kitne", "total alert", "alerts"):
        bands = a.risk_band.value_counts().to_dict()
        return (f"There are **{len(a):,} alerts** out of {len(df):,} transactions ({len(a) / max(len(df), 1):.2%}). By risk band: "
                + ", ".join(f"{k} {v}" for k, v in bands.items()) + "."), None
    if _has(ql, "email", "mail"):
        return "Automatic emails go out for new Critical alerts. Configure SMTP in **Admin Panel -> Settings**; without SMTP, emails are saved to `outputs/email_outbox/`.", None
    if _has(ql, "report", "pdf", "excel", "csv", "download"):
        return "Open the **Reports** page to download PDF, Excel or CSV reports for the current filters.", None
    llm = _claude(q, _summary(df, metrics), model)
    if llm:
        return llm, None
    return "I did not understand that. " + HELP, None
