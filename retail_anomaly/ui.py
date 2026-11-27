"""Streamlit UI: login, sidebar, and all dashboard pages."""
import inspect
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

from . import chatbot, db, evaluation as ev, explain as ex, features as F, generator, notify, pipeline, reports, theme
from .config import BAND_COLORS, OUTBOX, SCORED, STORES, TRANSACTIONS
from .models import NAME_OF, SHORT

BAND_ORDER = ["Critical", "High", "Medium", "Low"]
RAW_COLS = generator.COLUMNS
_KEYS = {"n": 0}


# ------------------------------------------------------------------ small helpers
def _kw(fn):
    """Version-proof 'stretch to container width' kwargs (new Streamlit uses width='stretch', old uses use_container_width)."""
    try:
        p = inspect.signature(fn).parameters
        if "width" in p and p["width"].default == "stretch":
            return {}
        if "use_container_width" in p:
            return {"use_container_width": True}
    except Exception:
        pass
    return {}


def reset_keys():
    _KEYS["n"] = 0


def _key(prefix="c"):
    _KEYS["n"] += 1
    return f"{prefix}{_KEYS['n']}"


def table(df, **k):
    st.dataframe(df, hide_index=True, **_kw(st.dataframe), **k)


def show(fig, h=330, key=None):
    dark = st.session_state.get("dark", True)
    fig.update_layout(template="plotly_dark" if dark else "plotly_white", height=h, margin=dict(l=10, r=10, t=40, b=10),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", legend=dict(orientation="h", y=-0.2))
    st.plotly_chart(fig, key=key or _key("pc"), **_kw(st.plotly_chart))


def vc(series, name):
    """value_counts as a 2-column DataFrame [name, n] that behaves the same in every pandas version."""
    return series.value_counts().rename_axis(name).reset_index(name="n")


def card(title, body_html=""):
    st.markdown(f"<div class='rc-card'><div class='rc-title'>{title}</div>{body_html}</div>", unsafe_allow_html=True)


def _fragment(run_every=None):
    if hasattr(st, "fragment"):
        return st.fragment(run_every=run_every)
    return lambda fn: fn


def money(x):
    return f"Rs {x:,.0f}"


def store_table(df):
    if df.empty:
        return pd.DataFrame()
    g = df.groupby("store_id")
    t = pd.DataFrame({"transactions": g.size(), "alerts": g["is_alert"].sum(), "critical": g["risk_band"].apply(lambda s: int((s == "Critical").sum())),
                      "avg_risk": g["risk_score"].mean(), "p99_risk": g["risk_score"].quantile(.99),
                      "money_at_risk": df[df.is_alert == 1].groupby("store_id")["amount"].sum()}).fillna(0)
    t["alert_rate_%"] = 100 * t["alerts"] / t["transactions"].clip(lower=1)
    rel = (t["alert_rate_%"] / max(t["alert_rate_%"].max(), 1e-9)) * 100
    t["risk_index"] = (0.5 * rel + 0.5 * t["p99_risk"]).round(0)
    t["area"] = [STORES.get(s, (0, 0, ""))[2] for s in t.index]
    return t.reset_index().sort_values("risk_index", ascending=False).round(2)


# ------------------------------------------------------------------ data
@st.cache_data(show_spinner=False)
def _read(path, mtime):
    d = pd.read_csv(path, parse_dates=["timestamp"])
    d["reason_code"] = d["reason_code"].fillna("")
    return d


@st.cache_resource(show_spinner=False)
def _engine(mtime):
    return pipeline.load_engine()


def get_engine():
    from .config import MODEL
    return _engine(MODEL.stat().st_mtime)


def load_scored():
    if not SCORED.exists() or not pipeline.MODEL.exists():
        with st.spinner("First launch: creating sample data and training 5 AI models (about 1 minute)..."):
            pipeline.run_pipeline(user="first_run")
    return _read(str(SCORED), SCORED.stat().st_mtime)


def refresh_all():
    st.cache_data.clear()
    st.cache_resource.clear()


def apply_filters(df, f):
    d = df
    if f.get("d0") is not None:
        d = d[(d["timestamp"] >= pd.Timestamp(f["d0"])) & (d["timestamp"] < pd.Timestamp(f["d1"]) + timedelta(days=1))]
    if f.get("stores"):
        d = d[d["store_id"].isin(f["stores"])]
    if f.get("min_risk", 0) > 0:
        d = d[d["risk_score"] >= f["min_risk"]]
    q = (f.get("q") or "").strip()
    if q:
        m = pd.Series(False, index=d.index)
        for c in ["transaction_id", "customer_id", "store_id", "category", "reason_code", "payment_method"]:
            m |= d[c].astype(str).str.contains(q, case=False, regex=False, na=False)
        d = d[m]
    return d


# ------------------------------------------------------------------ login
def login_page():
    S = st.session_state
    st.markdown("<div class='hero'><h2>🛡️ Retail Anomaly Command Centre</h2><p>Sign in to monitor fraud, faults and data errors across the Delhi store network.</p></div>", unsafe_allow_html=True)
    _, mid, _ = st.columns([1, 1.2, 1])
    with mid:
        locked = time.time() < S.get("lock_until", 0)
        with st.form("login"):
            u = st.text_input("Username")
            p = st.text_input("Password", type="password")
            ok = st.form_submit_button("Sign in", type="primary")
        if ok:
            if locked:
                st.error("Too many failed attempts. Wait 30 seconds.")
            else:
                user = db.authenticate(u, p)
                if user:
                    S.user, S.fails = user, 0
                    db.audit(user["username"], "login")
                    st.rerun()
                S.fails = S.get("fails", 0) + 1
                if S.fails >= 5:
                    S.lock_until, S.fails = time.time() + 30, 0
                db.audit(u or "?", "login_failed")
                st.error("Invalid username or password.")
        with st.expander("Demo accounts (change these in Admin Panel)"):
            st.markdown("| Role | Username | Password |\n|---|---|---|\n| Admin | `admin` | `Admin@123` |\n| Analyst | `analyst` | `Analyst@123` |\n| Viewer | `viewer` | `Viewer@123` |")
        st.toggle("🌙 Dark mode", key="dark")


# ------------------------------------------------------------------ sidebar / context
def render_sidebar(full):
    S = st.session_state; user = S.user
    pages = list(PAGES)
    if not db.can(user["role"], "admin"):
        pages = [p for p in pages if "Admin" not in p]
    with st.sidebar:
        st.markdown("### 🛡️ Retail SOC")
        st.caption(f"👤 {user['full_name'] or user['username']}  ·  role: **{user['role']}**")
        page = st.radio("Navigation", pages, label_visibility="collapsed", key="nav")
        st.divider()
        st.toggle("🌙 Dark mode", key="dark")
        st.radio("Explanation language", ["English", "Hinglish"], horizontal=True, key="lang")
        with st.expander("🔍 Search & filters", expanded=False):
            q = st.text_input("Quick search", placeholder="txn / customer / store / reason", key="f_q")
            dmin, dmax = full["timestamp"].min().date(), full["timestamp"].max().date()
            dr = st.date_input("Date range", value=(dmin, dmax), min_value=dmin, max_value=dmax, key="f_dates")
            d0, d1 = (dr[0], dr[-1]) if isinstance(dr, (tuple, list)) and len(dr) else (dmin, dmax)
            stores = st.multiselect("Stores", sorted(full["store_id"].unique()), key="f_stores")
            mr = st.slider("Minimum risk score", 0, 100, 0, key="f_risk")
        components.html(theme.fullscreen_html(S.get("dark", True)), height=46)
        c1, c2 = st.columns(2)
        if c1.button("🔄 Reload"):
            refresh_all(); st.rerun()
        if c2.button("🚪 Logout"):
            db.audit(user["username"], "logout")
            for k in list(S.keys()):
                if k != "dark":
                    del S[k]
            st.rerun()
        st.caption(f"Updated {datetime.now():%H:%M:%S}")
    return page, dict(q=q, d0=d0, d1=d1, stores=stores, min_risk=mr)


def make_ctx(full, flt):
    S = st.session_state
    df = apply_filters(full, flt)
    return dict(full=full, df=df, user=S.user, dark=S.get("dark", True), lang="hi" if S.get("lang") == "Hinglish" else "en",
                can_edit=db.can(S.user["role"], "edit_alerts"), filtered=len(df) != len(full))


# ------------------------------------------------------------------ 1. COMMAND CENTER
def page_overview(ctx):
    df = ctx["df"]; a = df[df.is_alert == 1]
    st.markdown("<div class='hero'><h2><span class='live-dot'></span>Command Center</h2><p>AI fraud & anomaly monitoring across the Delhi store network</p></div>", unsafe_allow_html=True)
    if df.empty:
        st.warning("No transactions match the current filters."); return
    daily = df.groupby(df["timestamp"].dt.date).agg(tx=("transaction_id", "size"), al=("is_alert", "sum")).reset_index()
    daily.columns = ["day", "tx", "al"]
    cases = db.alerts_df(); open_n = int((~cases["status"].str.startswith("Resolved")).sum()) if len(cases) else 0
    items = [dict(label="Transactions", value=len(df), icon="🧾", color="#6c8cff", sub=f"{df.store_id.nunique()} stores", spark=daily.tx.tail(30).tolist()),
             dict(label="Alerts", value=len(a), icon="🚨", color="#e5484d", sub=f"{len(a) / max(len(df), 1):.2%} of transactions", spark=daily.al.tail(30).tolist()),
             dict(label="Critical", value=int((a.risk_band == "Critical").sum()), icon="🔥", color="#f76b15", sub="risk 75+"),
             dict(label="Money at risk", value=float(a.amount.sum()), prefix="Rs ", icon="💰", color="#f5c518", sub="amount under alert"),
             dict(label="Avg alert risk", value=float(a.risk_score.mean()) if len(a) else 0, suffix="/100", icon="🎯", color="#8b7cf6", sub="0 safe - 100 severe"),
             dict(label="Open cases", value=open_n, icon="📂", color="#30a46c", sub="awaiting review")]
    components.html(theme.kpi_html(items, ctx["dark"]), height=150)

    c1, c2 = st.columns([2, 1])
    with c1:
        fig = px.area(daily, x="day", y="al", title="Alerts per day", labels={"al": "alerts", "day": ""}, color_discrete_sequence=["#e5484d"])
        show(fig)
    with c2:
        if len(a):
            fig = px.pie(vc(a.risk_band, "band"), names="band", values="n", hole=.55, title="Alerts by risk band", color="band", color_discrete_map=BAND_COLORS)
            show(fig)
    c3, c4, c5 = st.columns(3)
    with c3:
        h = a.groupby("hour").size().reindex(range(0, 24), fill_value=0).rename_axis("hour").reset_index(name="alerts")
        show(px.bar(h, x="hour", y="alerts", title="Alerts by hour of day", color_discrete_sequence=["#8b7cf6"]), 280)
    with c4:
        s = store_table(df)
        show(px.bar(s, x="store_id", y="risk_index", color="risk_index", color_continuous_scale="YlOrRd", range_color=[0, 100], title="Store risk index"), 280)
    with c5:
        r = a["reason_code"].str.split("|").explode()
        r = vc(r[r != ""], "reason").head(8)
        show(px.bar(r, x="n", y="reason", orientation="h", title="Top reasons", color_discrete_sequence=["#22c1c3"]), 280)

    c6, c7 = st.columns([1, 1])
    with c6:
        st.markdown("#### 📡 Activity feed")
        items = []
        for r_ in a.sort_values("timestamp", ascending=False).head(6).itertuples():
            items.append((r_.timestamp.strftime("%d %b %H:%M"), "🚨", f"{theme.pill(r_.risk_band, BAND_COLORS[r_.risk_band])} <b>{r_.transaction_id}</b> {money(r_.amount)} at {r_.store_id}<br><small>{r_.reason_code.replace('|', ' · ')}</small>", BAND_COLORS[r_.risk_band]))
        for r_ in db.audit_df(5).itertuples():
            items.append((r_.ts[5:16], "👤", f"{r_.user}: {r_.action} <small>{r_.detail}</small>", "#6c8cff"))
        st.markdown(theme.feed_html(items), unsafe_allow_html=True)
    with c7:
        st.markdown("#### 🔥 Highest-risk alerts")
        top = a.sort_values("risk_score", ascending=False).head(10)[["transaction_id", "store_id", "category", "amount", "risk_score", "reason_code"]]
        table(top, column_config={"risk_score": st.column_config.ProgressColumn("Risk", min_value=0, max_value=100, format="%d")})
    if len(a):
        t = a.groupby(["category", "store_id"]).agg(amount=("amount", "sum"), risk=("risk_score", "mean")).reset_index()
        show(px.treemap(t, path=["category", "store_id"], values="amount", color="risk", color_continuous_scale="YlOrRd", title="Money at risk: category -> store"), 360)


# ------------------------------------------------------------------ explain panel (shared)
def _lookup(tid, ctx):
    r = ctx["full"][ctx["full"].transaction_id == tid]
    if r.empty:
        buf = st.session_state.get("live", {}).get("buf")
        if buf is not None and len(buf):
            r = buf[buf.transaction_id == tid]
    return None if r.empty else r.iloc[0]


def _gauge(value, title="Risk score"):
    col = BAND_COLORS["Low"] if value < 30 else BAND_COLORS["Medium"] if value < 55 else BAND_COLORS["High"] if value < 75 else BAND_COLORS["Critical"]
    return go.Figure(go.Indicator(mode="gauge+number", value=float(value), title={"text": title},
                                  gauge={"axis": {"range": [0, 100]}, "bar": {"color": col},
                                         "steps": [{"range": [0, 30], "color": "rgba(48,164,108,.25)"}, {"range": [30, 55], "color": "rgba(245,197,24,.25)"},
                                                   {"range": [55, 75], "color": "rgba(247,107,21,.25)"}, {"range": [75, 100], "color": "rgba(229,72,77,.25)"}]}))


def _explain_panel(row, ctx):
    B = get_engine()["B"]
    c1, c2, c3 = st.columns([1, 1.5, 1.3])
    with c1:
        show(_gauge(row["risk_score"]), 250)
        st.markdown(theme.pill(row["risk_band"], BAND_COLORS.get(row["risk_band"], "#888")) + f" &nbsp; {int(row['models_flagged'])}/5 AI models agree", unsafe_allow_html=True)
    with c2:
        st.markdown("**🧠 Why was this flagged?** " + ("(Hinglish)" if ctx["lang"] == "hi" else "(English)"))
        reasons = ex.explain_row(row, ctx["lang"])
        if not reasons:
            st.success("Nothing unusual: this transaction looks normal compared with its peers.")
        for r in reasons:
            st.markdown(f"- **{r['code'].replace('_', ' ').title()}**: {r['text']}")
        st.caption(f"{row['transaction_id']} · {row['store_id']} · {row['category']} · {row['payment_method']} · {money(row['amount'])} · {row['timestamp']:%d %b %Y %H:%M}")
    with c3:
        cb = ex.contributions(row, B)
        fig = px.bar(cb, x="deviation", y="feature", orientation="h", title="What pushed the score up", color="deviation", color_continuous_scale="OrRd")
        fig.update_yaxes(autorange="reversed"); fig.update_coloraxes(showscale=False)
        show(fig, 250)
    d1, d2 = st.columns(2)
    with d1:
        names = [NAME_OF[m] for m in SHORT]; vals = [float(row["depth_" + m]) for m in SHORT]
        fig = go.Figure(go.Scatterpolar(r=vals + vals[:1], theta=names + names[:1], fill="toself", line_color="#8b7cf6"))
        fig.update_layout(polar=dict(radialaxis=dict(range=[0, max(4, max(vals) + .2)])), title="Each AI model's opinion (2 = top 1% unusual)")
        show(fig, 300)
    with d2:
        comp = pd.DataFrame({"what": ["This bill (ex-GST)", "Store/category usual", "Customer's usual"],
                             "Rs": [row["amount_net_est"], row["peer_median"], row["cust_median"]]})
        show(px.bar(comp, x="what", y="Rs", title="Bill vs normal behaviour", color="what", color_discrete_sequence=["#e5484d", "#6c8cff", "#30a46c"]), 300)


# ------------------------------------------------------------------ 2. LIVE MONITOR
def _live_init(ctx):
    S = st.session_state
    if "live" not in S:
        last = ctx["full"]["timestamp"].max()
        S.live = dict(buf=pd.DataFrame(), sim=(last + timedelta(days=1)).replace(hour=9, minute=0, second=0).to_pydatetime(),
                      rng=np.random.default_rng(), n=0, events=[], alerts=0, tx=0, ms=0.0, mails=0)
    return S.live


def _live_tick(L, n, rate, user):
    eng = get_engine(); t0 = time.time()
    raw, L["sim"] = generator.generate_live_batch(n, L["rng"], eng["B"]["cust_ids"], L["sim"], rate, L["n"])
    context = L["buf"][RAW_COLS].tail(300) if len(L["buf"]) else None
    sc = pipeline.score_frame(raw, eng, context=context)
    L["buf"] = pd.concat([L["buf"], sc], ignore_index=True).tail(800)
    L["n"] += n; L["tx"] += n
    al = sc[sc.is_alert == 1]; L["alerts"] += len(al)
    new_ids = db.sync_alerts(al, source="live") if len(al) else []
    for r in al.itertuples():
        L["events"].insert(0, (r.timestamp.strftime("%H:%M:%S"), "🚨", f"{theme.pill(r.risk_band, BAND_COLORS[r.risk_band])} <b>{r.transaction_id}</b> {money(r.amount)} at {r.store_id}<br><small>{r.reason_code.replace('|', ' · ')}</small>", BAND_COLORS[r.risk_band]))
    if new_ids:
        res = notify.notify_new_alerts(al[al.transaction_id.isin(new_ids)], user)
        if res:
            L["mails"] += 1
            L["events"].insert(0, (datetime.now().strftime("%H:%M:%S"), "✉️", f"Email alert: {res['detail']}", "#8b7cf6"))
    L["events"] = L["events"][:40]
    L["ms"] = (time.time() - t0) * 1000


def page_live(ctx):
    S = st.session_state; L = _live_init(ctx); user = ctx["user"]["username"]
    st.markdown("<div class='hero'><h2><span class='live-dot'></span>Real-Time Transaction Monitoring</h2><p>Simulated POS stream. Every new transaction is scored instantly by the 5 AI models and high-risk ones become alerts.</p></div>", unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    run = c1.toggle("▶ Streaming", key="live_on")
    c2.slider("Transactions per tick", 1, 40, 12, key="live_n")
    c3.slider("Injected anomaly rate %", 0, 20, 5, key="live_rate")
    c4.slider("Refresh every (seconds)", 1, 10, 2, key="live_sec")
    b1, b2, _ = st.columns([1, 1, 4])
    if b1.button("⏭ Step once"):
        _live_tick(L, S.live_n, S.live_rate / 100, user)
    if b2.button("↺ Reset stream"):
        del S["live"]; st.rerun()

    @_fragment(run_every=f"{S.get('live_sec', 2)}s" if run else None)
    def view():
        L = st.session_state.live
        if st.session_state.get("live_on"):
            _live_tick(L, st.session_state.get("live_n", 12), st.session_state.get("live_rate", 5) / 100, user)
        buf = L["buf"]
        k = st.columns(5)
        k[0].metric("Transactions streamed", f"{L['tx']:,}"); k[1].metric("Alerts raised", L["alerts"])
        k[2].metric("Live alert rate", f"{L['alerts'] / max(L['tx'], 1):.1%}")
        k[3].metric("Avg risk (last 50)", f"{buf.risk_score.tail(50).mean():.0f}" if len(buf) else "-"); k[4].metric("Scoring time / tick", f"{L['ms']:.0f} ms")
        if buf.empty:
            st.info("Switch on **Streaming** or press **Step once** to start the live feed."); return
        fig = px.scatter(buf.tail(400), x="timestamp", y="risk_score", color="risk_band", color_discrete_map=BAND_COLORS,
                         category_orders={"risk_band": BAND_ORDER}, hover_data=["transaction_id", "store_id", "amount"], title="Risk score of every incoming transaction")
        fig.add_hline(y=db.get_settings()["alert_risk"], line_dash="dash", line_color="#e5484d")
        show(fig, 300, key="live_scatter")
        g1, g2, g3 = st.columns([1, 1.3, 1.3])
        with g1:
            show(_gauge(float(buf.risk_score.tail(50).mean()), "Live avg risk"), 250, key="live_gauge")
            recent = buf.tail(200)
            if (recent["is_alert"] == 1).any():
                show(px.bar(vc(recent["store_id"][recent["is_alert"] == 1], "store").sort_values("store"), x="store", y="n", title="Live alerts by store"), 200, key="live_store")
            else:
                st.caption("No alerts in the last 200 transactions.")
        with g2:
            st.markdown("#### 📡 Live activity feed")
            st.markdown(theme.feed_html(L["events"], "Waiting for alerts..."), unsafe_allow_html=True)
        with g3:
            st.markdown("#### Latest transactions")
            t = buf.tail(12).iloc[::-1][["transaction_id", "store_id", "amount", "risk_score", "risk_band"]]
            table(t, column_config={"risk_score": st.column_config.ProgressColumn("Risk", min_value=0, max_value=100, format="%d")})
    view()


# ------------------------------------------------------------------ 3. ALERT MANAGEMENT
def _s(v):
    return "" if v is None or (not isinstance(v, str) and pd.isna(v)) else str(v)


def page_alerts(ctx):
    user = ctx["user"]["username"]; can_edit = ctx["can_edit"]
    st.markdown("## 🚨 Alert Management")
    cases = db.alerts_df()
    if cases.empty:
        st.info("No alert cases yet. Run a scoring batch or start the Live Monitor."); return
    cnt = cases.status.value_counts()
    cols = st.columns(len(db.STATUSES) + 1)
    for c, s_ in zip(cols, db.STATUSES):
        c.metric(s_, int(cnt.get(s_, 0)))
    overdue = int(((cases.status == "New") & (pd.to_datetime(cases.created_at) < datetime.now() - timedelta(hours=24))).sum())
    cols[-1].metric("Overdue (>24h, New)", overdue)
    f = st.columns(5)
    fs = f[0].multiselect("Status", db.STATUSES, key="al_status")
    fb = f[1].multiselect("Risk band", BAND_ORDER, key="al_band")
    fst = f[2].multiselect("Store", sorted(cases.store_id.dropna().unique()), key="al_store")
    fa = f[3].text_input("Assignee", key="al_assignee")
    fq = f[4].text_input("Search", key="al_q")
    v = cases
    if fs: v = v[v.status.isin(fs)]
    if fb: v = v[v.band.isin(fb)]
    if fst: v = v[v.store_id.isin(fst)]
    if fa: v = v[v.assignee.fillna("").str.contains(fa, case=False, regex=False)]
    if fq: v = v[v.apply(lambda r: fq.lower() in " ".join(map(str, r.values)).lower(), axis=1)]
    EDIT = ["status", "priority", "assignee", "notes"]
    cols_ = ["transaction_id", "risk", "band", "store_id", "amount", "reason_code"] + EDIT
    view = v.head(200)[cols_].reset_index(drop=True)
    st.caption(f"Showing {len(view)} of {len(v)} matching alerts (highest risk first)." + ("" if can_edit else "  Read-only: your role cannot edit alerts."))
    edited = st.data_editor(view, key="alert_editor", hide_index=True, **_kw(st.data_editor),
                            disabled=[c for c in cols_ if c not in EDIT] if can_edit else True,
                            column_config={"status": st.column_config.SelectboxColumn("Status", options=db.STATUSES),
                                           "priority": st.column_config.SelectboxColumn("Priority", options=db.PRIORITIES),
                                           "risk": st.column_config.ProgressColumn("Risk", min_value=0, max_value=100, format="%d"),
                                           "amount": st.column_config.NumberColumn("Amount", format="Rs %.0f")})
    if can_edit:
        if st.button("💾 Save changes", type="primary"):
            n = 0
            for i in range(len(view)):
                chg = {c: _s(edited.iloc[i][c]) for c in EDIT if _s(edited.iloc[i][c]) != _s(view.iloc[i][c])}
                if chg and db.update_alert(view.iloc[i]["transaction_id"], user, **chg):
                    n += 1
                    if chg.get("status", "").startswith("Resolved"):
                        pipeline.append_feedback(view.iloc[i]["transaction_id"], "True positive" if "True" in chg["status"] else "False positive", user)
            db.audit(user, "alerts_updated", f"{n} alerts edited")
            st.success(f"Saved {n} change(s)."); time.sleep(.6); st.rerun()
        with st.expander("⚡ Bulk actions"):
            sel = st.multiselect("Select alerts", view.transaction_id.tolist(), key="bulk_sel")
            b1, b2, b3 = st.columns(3)
            bs = b1.selectbox("Set status", ["(no change)"] + db.STATUSES, key="bulk_status")
            ba = b2.text_input("Assign to", value=user, key="bulk_assign")
            if b3.button("Apply to selected") and sel:
                for t in sel:
                    chg = {}
                    if bs != "(no change)": chg["status"] = bs
                    if ba: chg["assignee"] = ba
                    db.update_alert(t, user, **chg)
                db.audit(user, "bulk_update", f"{len(sel)} alerts"); st.success(f"Updated {len(sel)} alerts."); st.rerun()
    st.divider()
    if view.empty:
        return
    tid = st.selectbox("🔎 Open alert details", view.transaction_id.tolist(), key="al_open")
    row = _lookup(tid, ctx)
    if row is not None:
        _explain_panel(row, ctx)
    ev_ = db.events_df(tid)
    st.markdown("**Case history**")
    table(ev_) if len(ev_) else st.caption("No history yet.")
    if can_edit:
        cc1, cc2 = st.columns([4, 1])
        note = cc1.text_input("Add comment", key="al_note")
        if cc2.button("Post") and note:
            db.add_event(tid, user, "comment", note); st.rerun()


# ------------------------------------------------------------------ 4. EXPLORER + EXPLAINABLE AI
def page_explorer(ctx):
    df = ctx["df"]
    st.markdown("## 🔎 Transaction Explorer & Explainable AI")
    f = st.columns(5)
    cats = f[0].multiselect("Category", sorted(df.category.unique()), key="ex_cat")
    pays = f[1].multiselect("Payment", sorted(df.payment_method.unique()), key="ex_pay")
    bands = f[2].multiselect("Risk band", BAND_ORDER, key="ex_band")
    only = f[3].toggle("Alerts only", value=True, key="ex_only")
    ctype = f[4].selectbox("Customer type", ["All", "Known", "Guest"], key="ex_ct")
    lo, hi = float(df.amount.min()), float(df.amount.max())
    arange = st.slider("Amount range (Rs)", lo, hi, (lo, hi), key="ex_amt") if hi > lo else (lo, hi)
    v = df
    if cats: v = v[v.category.isin(cats)]
    if pays: v = v[v.payment_method.isin(pays)]
    if bands: v = v[v.risk_band.isin(bands)]
    if only: v = v[v.is_alert == 1]
    if ctype != "All": v = v[v.is_guest == (1 if ctype == "Guest" else 0)]
    v = v[v.amount.between(*arange)].sort_values("risk_score", ascending=False)
    st.caption(f"{len(v):,} transactions match (showing top 300 by risk).")
    cols = ["transaction_id", "timestamp", "store_id", "customer_id", "category", "payment_method", "amount", "risk_score", "risk_band", "reason_code"]
    table(v.head(300)[cols], column_config={"risk_score": st.column_config.ProgressColumn("Risk", min_value=0, max_value=100, format="%d")})
    st.download_button("⬇ Download these rows (CSV)", reports.to_csv_bytes(v[cols]), "filtered_transactions.csv", "text/csv")
    st.divider()
    st.markdown("### 🧠 Explain a transaction (Fraud kyun detect hua?)")
    manual = st.text_input("Type a transaction ID, or pick one below", key="ex_manual")
    pick = st.selectbox("Pick from results", v.head(200).transaction_id.tolist() or ["(none)"], key="ex_pick")
    tid = manual.strip() or pick
    row = _lookup(tid, ctx)
    if row is None:
        st.info("Transaction not found."); return
    _explain_panel(row, ctx)
    with st.expander("Raw record"):
        st.json({k: (str(x) if not isinstance(x, (int, float, str)) else x) for k, x in row[RAW_COLS].items()})


# ------------------------------------------------------------------ 5. CUSTOMER BEHAVIOUR
def customer_table(df):
    k = df[df.is_guest == 0]
    if k.empty:
        return pd.DataFrame()
    k = k.assign(night=((k.hour < 7) | (k.hour >= 23)).astype(int))
    a = k.groupby("customer_id").agg(purchases=("transaction_id", "size"), spend=("amount", "sum"), avg_bill=("amount", "mean"),
                                     max_risk=("risk_score", "max"), alerts=("is_alert", "sum"), night_share=("night", "mean"),
                                     categories=("category", "nunique")).reset_index()
    a["segment"] = np.select([(a.alerts >= 2) | (a.max_risk >= 75), a.spend >= a.spend.quantile(.9), a.purchases >= a.purchases.quantile(.75)],
                             ["Suspicious", "VIP", "Frequent"], default="Occasional")
    return a.round(2)


def page_customers(ctx):
    df = ctx["df"]
    st.markdown("## 👥 Customer Behaviour Analysis")
    agg = customer_table(df)
    if agg.empty:
        st.info("No known-customer transactions in the current filter."); return
    k = st.columns(4)
    k[0].metric("Known customers", f"{len(agg):,}"); k[1].metric("Guest checkout share", f"{df.is_guest.mean():.1%}")
    k[2].metric("Suspicious customers", int((agg.segment == "Suspicious").sum())); k[3].metric("Average bill", money(df.amount.mean()))
    c1, c2 = st.columns(2)
    with c1:
        show(px.bar(vc(agg.segment, "segment"), x="segment", y="n", color="segment", title="Customer segments",
                    color_discrete_map={"Suspicious": "#e5484d", "VIP": "#8b7cf6", "Frequent": "#22c1c3", "Occasional": "#9aa1c0"}), 300)
    with c2:
        smp = agg.sample(min(3000, len(agg)), random_state=3)
        show(px.scatter(smp, x="purchases", y="avg_bill", color="segment", size=smp.max_risk.clip(lower=5), log_y=True, title="Behaviour map: frequency vs bill size",
                        hover_data=["customer_id", "alerts"]), 300)
    c3, c4 = st.columns(2)
    with c3:
        g = df.groupby("is_guest").agg(transactions=("transaction_id", "size"), alert_rate=("is_alert", "mean"), avg_bill=("amount", "mean"), avg_risk=("risk_score", "mean")).reset_index()
        g["is_guest"] = g["is_guest"].map({0: "Known customer", 1: "Guest checkout"}); g["alert_rate"] = (g["alert_rate"] * 100).round(2)
        st.markdown("**Guest vs known customers** (guests have no history to verify)"); table(g.round(2))
    with c4:
        k_ = df[df.is_guest == 0]
        pv = k_.groupby([k_.timestamp.dt.dayofweek.rename("d"), "hour"]).size().unstack(fill_value=0).reindex(index=range(7), columns=range(24), fill_value=0)
        fig = px.imshow(pv.values, x=list(range(24)), y=["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], aspect="auto", color_continuous_scale="Purples", title="When customers shop (weekday x hour)")
        show(fig, 300)
    st.markdown("#### ⚠️ Highest-risk customers")
    table(agg.sort_values(["alerts", "max_risk"], ascending=False).head(20))
    st.markdown("#### 🔎 Customer profile")
    cid = st.text_input("Customer ID", value=str(agg.sort_values(["alerts", "max_risk"], ascending=False).customer_id.iloc[0]), key="cust_id")
    g = df[df.customer_id == cid]
    if g.empty:
        st.info("Customer not found in the current filter."); return
    p = st.columns(5)
    p[0].metric("Purchases", len(g)); p[1].metric("Total spend", money(g.amount.sum())); p[2].metric("Average bill", money(g.amount.mean()))
    p[3].metric("Alerts", int(g.is_alert.sum())); p[4].metric("Highest risk", f"{g.risk_score.max():.0f}")
    d1, d2, d3 = st.columns(3)
    with d1:
        show(px.scatter(g, x="timestamp", y="amount", color="risk_band", color_discrete_map=BAND_COLORS, log_y=True, title="Spend timeline (alerts in colour)"), 280)
    with d2:
        show(px.pie(vc(g.category, "category"), names="category", values="n", hole=.5, title="Favourite categories"), 280)
    with d3:
        show(px.histogram(g, x="hour", nbins=24, title="Shopping hours", color_discrete_sequence=["#8b7cf6"]), 280)


# ------------------------------------------------------------------ 6. STORES, HEATMAPS, MAP
def _heat(df, rowcol, colcol, metric):
    base = df.groupby([rowcol, colcol]).size().rename("tx")
    al = df[df.is_alert == 1].groupby([rowcol, colcol]).agg(alerts=("is_alert", "size"), money=("amount", "sum"))
    t = pd.concat([base, al], axis=1).fillna(0)
    t["rate"] = 100 * t["alerts"] / t["tx"].clip(lower=1)
    return t[{"Alert count": "alerts", "Alert rate %": "rate", "Money at risk": "money"}[metric]].unstack(fill_value=0)


def _risk_map(df, t):
    rows = []
    for r in t.itertuples():
        lat, lon, area = STORES.get(r.store_id, (28.63, 77.15, ""))
        rows.append(dict(name=f"{r.store_id} ({area})", lat=lat, lon=lon, risk=float(r.risk_index), size=18 + float(r.alerts) ** .5 * 1.6,
                         kind="Store", detail=f"{int(r.alerts)} alerts · risk index {r.risk_index:.0f}"))
    a = df[df.is_alert == 1]
    if len(a):
        a = a.sample(min(1200, len(a)), random_state=1)
        rng = np.random.default_rng(7)
        lat = np.array([STORES.get(s, (28.63, 77.15, ""))[0] for s in a.store_id]) + rng.normal(0, .008, len(a))
        lon = np.array([STORES.get(s, (28.63, 77.15, ""))[1] for s in a.store_id]) + rng.normal(0, .008, len(a))
        rows += [dict(name=tid, lat=la, lon=lo, risk=float(rk), size=6, kind="Alert", detail=f"{money(am)} · {rc}")
                 for tid, la, lo, rk, am, rc in zip(a.transaction_id, lat, lon, a.risk_score, a.amount, a.reason_code)]
    d = pd.DataFrame(rows)
    kw = dict(lat="lat", lon="lon", size="size", color="risk", hover_name="name", hover_data={"detail": True, "lat": False, "lon": False, "size": False, "risk": ":.0f"},
              color_continuous_scale="YlOrRd", range_color=[0, 100], zoom=9.6, center=dict(lat=28.63, lon=77.15), size_max=38)
    if hasattr(px, "scatter_map"):
        return px.scatter_map(d, map_style="open-street-map", **kw)
    return px.scatter_mapbox(d, mapbox_style="open-street-map", **kw)


def page_stores(ctx):
    df = ctx["df"]
    st.markdown("## 🏬 Store Risk Monitoring")
    t = store_table(df)
    if t.empty:
        st.info("No data for the current filters."); return
    tabs = st.tabs(["📋 Scorecard", "🔥 Fraud heatmaps", "🗺️ Interactive map"])
    with tabs[0]:
        cols = st.columns(len(t))
        for c, r in zip(cols, t.itertuples()):
            with c:
                show(_gauge(r.risk_index, f"{r.store_id}"), 230)
                st.caption(f"{STORES.get(r.store_id, ('', '', ''))[2]} · {int(r.alerts)} alerts · {money(r.money_at_risk)} at risk")
        table(t)
        a1, a2 = st.columns(2)
        with a1:
            show(px.bar(t, x="store_id", y=["alerts", "critical"], barmode="group", title="Alerts and critical alerts per store"), 300)
        with a2:
            al = df[df.is_alert == 1]
            d = al.groupby([al.timestamp.dt.date.rename("day"), "store_id"]).size().reset_index(name="alerts")
            show(px.line(d, x="day", y="alerts", color="store_id", title="Daily alerts by store"), 300)
    with tabs[1]:
        m1, m2 = st.columns(2)
        metric = m1.radio("Measure", ["Alert count", "Alert rate %", "Money at risk"], horizontal=True, key="heat_metric")
        kind = m2.selectbox("View", ["Store x Hour", "Category x Store", "Weekday x Hour", "Payment x Category"], key="heat_kind")
        d = df.assign(weekday=df.timestamp.dt.day_name())
        if kind == "Store x Hour":
            pv = _heat(d, "store_id", "hour", metric)
        elif kind == "Category x Store":
            pv = _heat(d, "category", "store_id", metric)
        elif kind == "Weekday x Hour":
            pv = _heat(d, "weekday", "hour", metric)
            pv = pv.reindex([x for x in ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"] if x in pv.index])
        else:
            pv = _heat(d, "payment_method", "category", metric)
        fig = px.imshow(pv.values, x=[str(c) for c in pv.columns], y=[str(i) for i in pv.index], aspect="auto", color_continuous_scale="Reds",
                        labels=dict(color=metric), title=f"{metric}: {kind}")
        show(fig, 460)
    with tabs[2]:
        st.caption("Bubbles = stores (size = alerts, colour = risk index). Dots = sample of individual alerts around each store. Map tiles need internet access.")
        show(_risk_map(df, t), 600)


# ------------------------------------------------------------------ 7. MODEL LAB & ACCURACY
def page_models(ctx):
    from sklearn.metrics import precision_recall_curve, roc_curve
    st.markdown("## 🧠 Model Lab & Accuracy Monitoring")
    m = pipeline.load_metrics(); df = ctx["full"]
    tabs = st.tabs(["Algorithms", "ROC / PR curves", "Accuracy over time", "Drift", "Reviewer feedback", "Retrain"])
    with tabs[0]:
        st.markdown("Five unsupervised algorithms vote; a weighted ensemble converts their opinions into one **0-100 risk score**.")
        desc = pd.DataFrame({"Algorithm": [NAME_OF[s] for s in SHORT],
                             "Good at spotting": ["Points that are easy to isolate with random splits (global outliers)", "Points in a sparse neighbourhood compared with neighbours (local outliers)",
                                                  "Behaviour outside the boundary of normal (non-linear kernel)", "Patterns the network cannot reconstruct (unusual combinations)",
                                                  "Simple statistical extremes (baseline)"]})
        table(desc)
        if m.get("models"):
            mt = pd.DataFrame(m["models"]); table(mt.round(3))
            show(px.bar(mt.melt("model", ["precision_top1pct", "recall_top1pct", "avg_precision", "auc"]), x="model", y="value", color="variable", barmode="group", title="Accuracy of each algorithm (labelled data)"), 340)
            w = m.get("weights", {})
            show(px.pie(names=[NAME_OF.get(k, k) for k in w], values=list(w.values()), hole=.5, title="Ensemble weights (tuned on a 300-case labelled sample)"), 300)
        else:
            st.info("Ground-truth labels are not available in this dataset, so per-model accuracy cannot be computed. Use reviewer feedback instead.")
    with tabs[1]:
        if "label" not in df:
            st.info("Needs a `label` column.")
        else:
            y = df["label"].values; fig = go.Figure(); fig2 = go.Figure()
            for name, col in [(NAME_OF[s], "depth_" + s) for s in SHORT] + [("AI Ensemble", "ensemble_score")]:
                fpr, tpr, _ = roc_curve(y, df[col].values); pr, rc, _ = precision_recall_curve(y, df[col].values)
                fig.add_trace(go.Scatter(x=fpr, y=tpr, name=name)); fig2.add_trace(go.Scatter(x=rc, y=pr, name=name))
            fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], name="random", line=dict(dash="dash", color="grey")))
            fig.update_layout(title="ROC curve", xaxis_title="False positive rate", yaxis_title="True positive rate")
            fig2.update_layout(title="Precision-Recall curve", xaxis_title="Recall", yaxis_title="Precision")
            c1, c2 = st.columns(2)
            with c1: show(fig, 380)
            with c2: show(fig2, 380)
    with tabs[2]:
        da = ev.daily_accuracy(df)
        if len(da):
            show(px.line(da, x="day", y=["precision", "recall", "f1"], title="Daily alert precision / recall / F1"), 320)
        am = m.get("alert_metrics")
        if am:
            c1, c2 = st.columns(2)
            with c1:
                z = np.array([[am["tn"], am["fp"]], [am["fn"], am["tp"]]])
                show(px.imshow(z, x=["Predicted normal", "Predicted alert"], y=["Actually normal", "Actually anomaly"], text_auto=True, color_continuous_scale="Purples", title="Confusion matrix at the alert threshold"), 320)
            with c2:
                st.metric("Alert precision", f"{am['precision']:.1%}"); st.metric("Recall (anomalies caught)", f"{am['recall']:.1%}")
                st.metric("False alarms", am["fp"]); st.metric("Missed anomalies", am["fn"])
        mh = db.metrics_history_df()
        if len(mh):
            st.markdown("**Training / batch history**"); table(mh.tail(20))
    with tabs[3]:
        dr = pd.DataFrame(m.get("drift", []))
        if dr.empty:
            st.info("No drift report yet.")
        else:
            st.caption("PSI compares the first half of the data with the second half. Below 0.10 stable · 0.10-0.25 moderate · above 0.25 major drift (retrain).")
            fig = px.bar(dr, x="psi", y="feature", orientation="h", title="Feature drift (PSI)", color="psi", color_continuous_scale="OrRd")
            fig.add_vline(x=.1, line_dash="dot"); fig.add_vline(x=.25, line_dash="dash", line_color="#e5484d")
            show(fig, 420)
    with tabs[4]:
        cases = db.alerts_df(); res = cases[cases.status.isin(["Resolved - True Fraud", "Resolved - False Positive"])]
        if len(res) == 0:
            st.info("No reviewed alerts yet. Mark alerts as 'Resolved - True Fraud' or 'Resolved - False Positive' in Alert Management; accuracy appears here.")
        else:
            res = res.assign(true=(res.status == "Resolved - True Fraud").astype(int))
            c1, c2, c3 = st.columns(3)
            c1.metric("Reviewed alerts", len(res)); c2.metric("Reviewer-confirmed precision", f"{res.true.mean():.1%}"); c3.metric("False positives", int((1 - res.true).sum()))
            bb = res.groupby("band")["true"].mean().mul(100).rename("precision_%").reset_index()
            show(px.bar(bb, x="band", y="precision_%", color="band", color_discrete_map=BAND_COLORS, title="Confirmed precision by risk band"), 300)
    with tabs[5]:
        st.write("Retraining refits baselines and all 5 models on the full transaction history and rescores everything.")
        if db.can(ctx["user"]["role"], "retrain"):
            if st.button("🔁 Retrain & rescore now", type="primary"):
                with st.spinner("Training models..."):
                    pipeline.run_pipeline(user=ctx["user"]["username"])
                refresh_all(); st.success("Done."); st.rerun()
        else:
            st.warning("Your role cannot retrain models.")


# ------------------------------------------------------------------ 8. REPORTS
def page_reports(ctx):
    df = ctx["df"]; a = df[df.is_alert == 1].sort_values("risk_score", ascending=False)
    st.markdown("## 📄 Reports (PDF · Excel · CSV)")
    st.caption("Reports use the current sidebar filters." + (" Filters are active." if ctx["filtered"] else ""))
    if df.empty:
        st.warning("No data for the current filters."); return
    stores = store_table(df); m = pipeline.load_metrics()
    reasons = vc(a.reason_code.str.split("|").explode().replace("", np.nan).dropna(), "reason").rename(columns={"n": "alerts"})
    cols = ["transaction_id", "timestamp", "store_id", "category", "payment_method", "amount", "risk_score", "risk_band", "reason_code"]
    kpis = {"Transactions": f"{len(df):,}", "Alerts": f"{len(a):,}", "Critical": f"{int((a.risk_band == 'Critical').sum())}", "Money at risk": money(a.amount.sum()),
            "Avg alert risk": f"{a.risk_score.mean():.0f}" if len(a) else "-", "Period": f"{df.timestamp.min():%d %b} - {df.timestamp.max():%d %b %Y}"}
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("#### 📕 Executive PDF")
        if st.button("Generate PDF"):
            models = pd.DataFrame(m.get("models", [])).round(3)
            st.session_state.rep_pdf = reports.build_pdf("Retail Anomaly Report", f"Generated {datetime.now():%d %b %Y %H:%M} by {ctx['user']['username']}", kpis,
                                                         [("Highest-risk alerts", a.head(25)[cols]), ("Store scorecard", stores), ("Top reasons", reasons.head(15)), ("Model accuracy", models)],
                                                         ("Alerts per store", stores.store_id, stores.alerts))
            db.audit(ctx["user"]["username"], "report_pdf")
        if "rep_pdf" in st.session_state:
            st.download_button("⬇ Download PDF", st.session_state.rep_pdf, "retail_anomaly_report.pdf", "application/pdf")
    with c2:
        st.markdown("#### 📗 Excel workbook")
        if st.button("Generate Excel"):
            kn = a[a.is_guest == 0]
            cust = kn.groupby("customer_id").agg(alerts=("is_alert", "sum"), max_risk=("risk_score", "max"), money=("amount", "sum")).reset_index().sort_values("alerts", ascending=False).head(500)
            st.session_state.rep_xlsx = reports.build_excel({"Summary": pd.DataFrame({"metric": list(kpis), "value": list(kpis.values())}), "Alerts": a[cols].head(50000),
                                                             "Stores": stores, "Reasons": reasons, "Customers at risk": cust, "Models": pd.DataFrame(m.get("models", [])), "Cases": db.alerts_df()})
            db.audit(ctx["user"]["username"], "report_excel")
        if "rep_xlsx" in st.session_state:
            st.download_button("⬇ Download Excel", st.session_state.rep_xlsx, "retail_anomaly_report.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    with c3:
        st.markdown("#### 📘 CSV exports")
        st.download_button("⬇ Alerts (CSV)", reports.to_csv_bytes(a[cols]), "alerts.csv", "text/csv")
        st.download_button("⬇ Store scorecard (CSV)", reports.to_csv_bytes(stores), "stores.csv", "text/csv")
        st.download_button("⬇ Case management (CSV)", reports.to_csv_bytes(db.alerts_df()), "cases.csv", "text/csv")
        if len(df) <= 300_000:
            st.download_button("⬇ All filtered transactions (CSV)", reports.to_csv_bytes(df[cols]), "transactions_filtered.csv", "text/csv")
    st.markdown("#### Preview")
    table(a.head(20)[cols])


# ------------------------------------------------------------------ 9. AI ASSISTANT
def page_chat(ctx):
    S = st.session_state
    st.markdown("## 🤖 AI Assistant")
    st.caption("Ask in English or Hinglish. Answers come from your live data. Set ANTHROPIC_API_KEY to let Claude answer open-ended questions too.")
    if "chat" not in S:
        S.chat = [{"role": "assistant", "text": chatbot.HELP, "table": None}]
    for msg in S.chat:
        with st.chat_message(msg["role"]):
            st.markdown(msg["text"])
            if msg.get("table") is not None:
                table(msg["table"])
    cols = st.columns(4)
    for i, sug in enumerate(chatbot.SUGGESTIONS[:4]):
        if cols[i].button(sug, key=f"sug{i}"):
            S.pending = sug
    q = st.chat_input("Ask about alerts, stores, customers, accuracy...")
    q = S.pop("pending", None) or q
    if q:
        text, tbl = chatbot.answer(q, ctx["df"], pipeline.load_metrics(), ctx["lang"], db.get_settings().get("claude_model", "claude-sonnet-5-5"))
        S.chat += [{"role": "user", "text": q, "table": None}, {"role": "assistant", "text": text, "table": tbl}]
        st.rerun()
    if st.button("🗑 Clear chat"):
        S.chat = [{"role": "assistant", "text": chatbot.HELP, "table": None}]; st.rerun()


# ------------------------------------------------------------------ 10. ADMIN PANEL
def page_admin(ctx):
    S = st.session_state; me = ctx["user"]["username"]
    st.markdown("## ⚙️ Admin Panel")
    tabs = st.tabs(["👤 Users", "🎛️ Settings & Email", "🧾 Audit log", "✉️ Email log", "🛠️ System"])
    with tabs[0]:
        users = db.users_df(); table(users)
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Add user**")
            with st.form("add_user", clear_on_submit=True):
                nu = st.text_input("Username"); nn = st.text_input("Full name"); ne = st.text_input("Email")
                nr = st.selectbox("Role", db.ROLES, index=1); npw = st.text_input("Password", type="password")
                if st.form_submit_button("Create user"):
                    try:
                        db.create_user(nu, npw, nr, nn, ne); db.audit(me, "user_created", nu); st.success("User created."); st.rerun()
                    except ValueError as e:
                        st.error(str(e))
        with c2:
            st.markdown("**Edit user**")
            sel = st.selectbox("User", users.username.tolist(), key="adm_user")
            cur = users[users.username == sel].iloc[0]
            role = st.selectbox("Role", db.ROLES, index=db.ROLES.index(cur.role), key="adm_role")
            active = st.checkbox("Active", value=bool(cur.active), key="adm_active")
            pw = st.text_input("New password (leave blank to keep)", type="password", key="adm_pw")
            b1, b2 = st.columns(2)
            if b1.button("Save user"):
                admins = users[(users.role == "admin") & (users.active == 1)]
                if sel == me and (role != "admin" or not active):
                    st.error("You cannot demote or deactivate yourself.")
                else:
                    db.update_user(sel, role=role, active=int(active))
                    try:
                        if pw: db.set_password(sel, pw)
                        db.audit(me, "user_updated", f"{sel} role={role} active={active}"); st.success("Saved."); st.rerun()
                    except ValueError as e:
                        st.error(str(e))
            if b2.button("Delete user"):
                if sel == me:
                    st.error("You cannot delete yourself.")
                else:
                    db.delete_user(sel); db.audit(me, "user_deleted", sel); st.rerun()
    with tabs[1]:
        s = db.get_settings()
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Detection thresholds**")
            ar = st.number_input("Alert risk threshold (0-100)", 1.0, 99.0, float(s["alert_risk"]), 1.0, key="s_ar")
            cr = st.number_input("Critical risk threshold", 1.0, 100.0, float(s["critical_risk"]), 1.0, key="s_cr")
            rc = st.number_input("Review cost per alert (Rs)", 0.0, 10000.0, float(s["review_cost"]), 10.0, key="s_rc")
            lf = st.number_input("Average loss per fraud (Rs)", 0.0, 1e7, float(s["loss_per_fraud"]), 100.0, key="s_lf")
            if st.button("Save thresholds"):
                db.save_settings({"alert_risk": ar, "critical_risk": cr, "review_cost": rc, "loss_per_fraud": lf}); db.audit(me, "settings_thresholds", f"alert={ar}")
                st.success("Saved. Click 'Re-apply threshold' under System to update existing alerts.")
        with c2:
            st.markdown("**Automatic email alerts**")
            ea = st.toggle("Auto-email new critical alerts", value=bool(s["email_auto"]), key="s_ea")
            emr = st.number_input("Email when risk >=", 1.0, 100.0, float(s["email_min_risk"]), 1.0, key="s_emr")
            eth = st.number_input("Minimum minutes between emails", 0, 1440, int(s["email_throttle_minutes"]), key="s_eth")
            to = st.text_input("Recipients (comma separated)", s["email_to"], key="s_to")
            fr = st.text_input("From address", s["email_from"], key="s_fr")
            h1, h2 = st.columns([2, 1])
            host = h1.text_input("SMTP host (e.g. smtp.gmail.com)", s["smtp_host"], key="s_host"); port = h2.number_input("Port", 1, 65535, int(s["smtp_port"]), key="s_port")
            su = st.text_input("SMTP username", s["smtp_user"], key="s_su"); sp = st.text_input("SMTP password / app password", s["smtp_password"], type="password", key="s_sp")
            tls = st.checkbox("Use STARTTLS", value=bool(s["smtp_tls"]), key="s_tls")
            b1, b2 = st.columns(2)
            if b1.button("Save email settings"):
                db.save_settings({"email_auto": ea, "email_min_risk": emr, "email_throttle_minutes": eth, "email_to": to, "email_from": fr, "smtp_host": host,
                                  "smtp_port": int(port), "smtp_user": su, "smtp_password": sp, "smtp_tls": tls}); db.audit(me, "settings_email"); st.success("Saved.")
            if b2.button("Send test email"):
                r = notify.send("[Retail Anomaly] Test email", "<h3>Test email</h3><p>Your email alerts are working.</p>", db.get_settings(), me)
                (st.success if r["status"] != "failed" else st.error)(r["detail"])
            st.caption("Without SMTP details, emails are saved as HTML files in outputs/email_outbox/. The SMTP password can also be set via the SMTP_PASSWORD environment variable.")
    with tabs[2]:
        table(db.audit_df(500))
    with tabs[3]:
        table(db.email_log_df(200))
        files = sorted(OUTBOX.glob("*.html"), reverse=True)[:20] if OUTBOX.exists() else []
        if files:
            pick = st.selectbox("Preview saved email", [f.name for f in files], key="outbox_pick")
            components.html((OUTBOX / pick).read_text(encoding="utf-8"), height=420, scrolling=True)
    with tabs[4]:
        s = db.get_settings()
        c1, c2 = st.columns(2)
        with c1:
            if st.button("Re-apply alert threshold to current data"):
                n, new = pipeline.reapply_threshold(s["alert_risk"], me); refresh_all(); st.success(f"{n} alerts at threshold {s['alert_risk']:.0f} ({new} new cases)."); st.rerun()
            if st.button("Run weekly threshold re-tune from reviewer feedback"):
                r = pipeline.retune_threshold(me); st.info(r["message"])
            if st.button("Retrain models & rescore"):
                with st.spinner("Training..."):
                    pipeline.run_pipeline(user=me)
                refresh_all(); st.success("Done."); st.rerun()
        with c2:
            rows = st.number_input("Rows for a new synthetic dataset", 5000, 1_000_000, 50_000, 5000, key="gen_rows")
            ok = st.checkbox("I understand this replaces data/transactions.csv and retrains", key="gen_ok")
            if st.button("Generate new dataset & retrain") and ok:
                with st.spinner("Generating and training (can take a few minutes for large datasets)..."):
                    generator.generate_transactions(int(rows)).to_csv(TRANSACTIONS, index=False)
                    pipeline.run_pipeline(user=me)
                db.audit(me, "dataset_regenerated", rows); refresh_all(); st.success("Done."); st.rerun()
            if st.button("Clear live-stream alerts from cases"):
                with db.conn() as c:
                    c.execute("DELETE FROM alerts WHERE source='live'")
                db.audit(me, "clear_live_alerts"); st.success("Cleared.")
            from .config import DB_PATH
            if DB_PATH.exists():
                st.download_button("⬇ Backup database", DB_PATH.read_bytes(), "retail_security_backup.db")


PAGES = {"🏠 Command Center": page_overview, "⚡ Live Monitor": page_live, "🚨 Alert Management": page_alerts, "🔎 Explorer & Explain": page_explorer,
         "👥 Customers": page_customers, "🏬 Stores & Map": page_stores, "🧠 Model Lab": page_models, "📄 Reports": page_reports,
         "🤖 AI Assistant": page_chat, "⚙️ Admin Panel": page_admin}
