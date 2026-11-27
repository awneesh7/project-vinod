"""SQLite storage: users/roles, alerts + case history, audit log, email log, metrics history, settings."""
import hashlib, hmac, json, os, secrets
import sqlite3
from contextlib import contextmanager
from datetime import datetime
import pandas as pd
from .config import DB_PATH, OUTPUT_DIR, SETTINGS, DEFAULT_SETTINGS

STATUSES = ["New", "Under Review", "Escalated", "Resolved - True Fraud", "Resolved - False Positive"]
PRIORITIES = ["P1 - Critical", "P2 - High", "P3 - Medium", "P4 - Low"]
ROLES = ["admin", "analyst", "viewer"]
DEFAULT_USERS = [("admin", "Admin@123", "admin", "System Administrator"),
                 ("analyst", "Analyst@123", "analyst", "Fraud Analyst"),
                 ("viewer", "Viewer@123", "viewer", "Store Manager (read-only)")]
PRIORITY_OF = {"Critical": PRIORITIES[0], "High": PRIORITIES[1], "Medium": PRIORITIES[2], "Low": PRIORITIES[3]}


def now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


@contextmanager
def conn():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(DB_PATH, timeout=30)
    c.row_factory = sqlite3.Row
    try:
        yield c
        c.commit()
    finally:
        c.close()


def _hash(pw, salt):
    return hashlib.pbkdf2_hmac("sha256", pw.encode("utf-8"), bytes.fromhex(salt), 150_000).hex()


def init_db():
    with conn() as c:
        c.executescript("""
        CREATE TABLE IF NOT EXISTS users(username TEXT PRIMARY KEY, pw_hash TEXT, salt TEXT, role TEXT, full_name TEXT,
            email TEXT, active INT DEFAULT 1, created_at TEXT, last_login TEXT);
        CREATE TABLE IF NOT EXISTS alerts(transaction_id TEXT PRIMARY KEY, created_at TEXT, timestamp TEXT, risk REAL, band TEXT,
            store_id TEXT, customer_id TEXT, amount REAL, category TEXT, reason_code TEXT, status TEXT DEFAULT 'New',
            priority TEXT, assignee TEXT DEFAULT '', notes TEXT DEFAULT '', updated_at TEXT, updated_by TEXT, source TEXT);
        CREATE TABLE IF NOT EXISTS alert_events(id INTEGER PRIMARY KEY AUTOINCREMENT, transaction_id TEXT, ts TEXT, user TEXT, action TEXT, detail TEXT);
        CREATE TABLE IF NOT EXISTS audit(id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, user TEXT, action TEXT, detail TEXT);
        CREATE TABLE IF NOT EXISTS email_log(id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, recipients TEXT, subject TEXT, status TEXT, detail TEXT);
        CREATE TABLE IF NOT EXISTS metrics_history(ts TEXT, rows INT, alerts INT, precision_top1 REAL, recall REAL, auc REAL, avg_precision REAL, max_psi REAL);
        """)
        if c.execute("SELECT COUNT(*) FROM users").fetchone()[0] == 0:
            for u, p, r, n in DEFAULT_USERS:
                salt = secrets.token_hex(16)
                c.execute("INSERT INTO users VALUES(?,?,?,?,?,?,1,?,NULL)", (u, _hash(p, salt), salt, r, n, f"{u}@example.com", now()))


# ---------------------------------------------------------------- users
def authenticate(username, password):
    with conn() as c:
        r = c.execute("SELECT * FROM users WHERE username=?", (username.strip().lower(),)).fetchone()
        if r and r["active"] and hmac.compare_digest(_hash(password, r["salt"]), r["pw_hash"]):
            c.execute("UPDATE users SET last_login=? WHERE username=?", (now(), r["username"]))
            return {"username": r["username"], "role": r["role"], "full_name": r["full_name"], "email": r["email"]}
    return None


def create_user(username, password, role="analyst", full_name="", email=""):
    username = username.strip().lower()
    if not username.replace("_", "").replace(".", "").isalnum():
        raise ValueError("Username may contain letters, digits, dot and underscore only.")
    if len(password) < 6:
        raise ValueError("Password must be at least 6 characters.")
    if role not in ROLES:
        raise ValueError("Invalid role.")
    salt = secrets.token_hex(16)
    with conn() as c:
        if c.execute("SELECT 1 FROM users WHERE username=?", (username,)).fetchone():
            raise ValueError("User already exists.")
        c.execute("INSERT INTO users VALUES(?,?,?,?,?,?,1,?,NULL)", (username, _hash(password, salt), salt, role, full_name, email, now()))


def set_password(username, password):
    if len(password) < 6:
        raise ValueError("Password must be at least 6 characters.")
    salt = secrets.token_hex(16)
    with conn() as c:
        c.execute("UPDATE users SET pw_hash=?, salt=? WHERE username=?", (_hash(password, salt), salt, username))


def update_user(username, **f):
    ok = {k: v for k, v in f.items() if k in ("role", "full_name", "email", "active")}
    if not ok:
        return
    with conn() as c:
        c.execute(f"UPDATE users SET {', '.join(k + '=?' for k in ok)} WHERE username=?", [*ok.values(), username])


def delete_user(username):
    with conn() as c:
        c.execute("DELETE FROM users WHERE username=?", (username,))


def users_df():
    with conn() as c:
        return pd.read_sql_query("SELECT username, full_name, role, email, active, created_at, last_login FROM users ORDER BY username", c)


def can(role, action):
    perms = {"admin": {"view", "edit_alerts", "reports", "retrain", "admin"}, "analyst": {"view", "edit_alerts", "reports", "retrain"},
             "viewer": {"view", "reports"}}
    return action in perms.get(role, set())


# ---------------------------------------------------------------- settings
def get_settings():
    s = dict(DEFAULT_SETTINGS)
    try:
        s.update(json.loads(SETTINGS.read_text(encoding="utf-8")))
    except Exception:
        pass
    if os.environ.get("SMTP_PASSWORD"):
        s["smtp_password"] = os.environ["SMTP_PASSWORD"]
    return s


def save_settings(d):
    s = get_settings(); s.update(d)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    SETTINGS.write_text(json.dumps(s, indent=2), encoding="utf-8")
    return s


# ---------------------------------------------------------------- audit & alerts
def audit(user, action, detail=""):
    with conn() as c:
        c.execute("INSERT INTO audit(ts,user,action,detail) VALUES(?,?,?,?)", (now(), user, action, str(detail)[:500]))


def audit_df(limit=500):
    with conn() as c:
        return pd.read_sql_query("SELECT ts, user, action, detail FROM audit ORDER BY id DESC LIMIT ?", c, params=(limit,))


def add_event(txn, user, action, detail=""):
    with conn() as c:
        c.execute("INSERT INTO alert_events(transaction_id,ts,user,action,detail) VALUES(?,?,?,?,?)", (txn, now(), user, action, str(detail)[:500]))


def events_df(txn=None, limit=300):
    with conn() as c:
        if txn:
            return pd.read_sql_query("SELECT ts, user, action, detail FROM alert_events WHERE transaction_id=? ORDER BY id DESC", c, params=(txn,))
        return pd.read_sql_query("SELECT transaction_id, ts, user, action, detail FROM alert_events ORDER BY id DESC LIMIT ?", c, params=(limit,))


def sync_alerts(df, source="batch"):
    """Insert alerts that are not yet in the case table. Existing cases (and their status) are never overwritten."""
    if df is None or df.empty:
        return []
    with conn() as c:
        have = {r[0] for r in c.execute("SELECT transaction_id FROM alerts")}
        new = df[~df["transaction_id"].isin(have)]
        rows = [(r.transaction_id, now(), str(r.timestamp), float(r.risk_score), r.risk_band, r.store_id,
                 None if pd.isna(r.customer_id) else str(r.customer_id), float(r.amount), r.category, r.reason_code, "New",
                 PRIORITY_OF.get(r.risk_band, PRIORITIES[3]), "", "", now(), "system", source) for r in new.itertuples()]
        c.executemany("INSERT OR IGNORE INTO alerts VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
    return list(new["transaction_id"])


def alerts_df():
    with conn() as c:
        return pd.read_sql_query("SELECT * FROM alerts ORDER BY risk DESC", c)


def update_alert(txn, user, **fields):
    ok = {k: v for k, v in fields.items() if k in ("status", "priority", "assignee", "notes")}
    with conn() as c:
        old = c.execute("SELECT * FROM alerts WHERE transaction_id=?", (txn,)).fetchone()
        if not old:
            return False
        changes = [(k, old[k], v) for k, v in ok.items() if (old[k] or "") != (v or "")]
        if not changes:
            return False
        sets = ", ".join(f"{k}=?" for k, _, _ in changes)
        c.execute(f"UPDATE alerts SET {sets}, updated_at=?, updated_by=? WHERE transaction_id=?", [*[v for _, _, v in changes], now(), user, txn])
        for k, o, v in changes:
            c.execute("INSERT INTO alert_events(transaction_id,ts,user,action,detail) VALUES(?,?,?,?,?)",
                      (txn, now(), user, f"{k} changed", f"{o or '-'} -> {v or '-'}"))
    return True


def log_email(recipients, subject, status, detail=""):
    with conn() as c:
        c.execute("INSERT INTO email_log(ts,recipients,subject,status,detail) VALUES(?,?,?,?,?)", (now(), recipients, subject, status, str(detail)[:400]))


def email_log_df(limit=200):
    with conn() as c:
        return pd.read_sql_query("SELECT ts, recipients, subject, status, detail FROM email_log ORDER BY id DESC LIMIT ?", c, params=(limit,))


def log_metrics(m):
    with conn() as c:
        c.execute("INSERT INTO metrics_history VALUES(?,?,?,?,?,?,?,?)", (now(), m.get("rows"), m.get("alerts"), m.get("precision_top1"),
                  m.get("recall"), m.get("auc"), m.get("avg_precision"), m.get("max_psi")))


def metrics_history_df():
    with conn() as c:
        return pd.read_sql_query("SELECT * FROM metrics_history ORDER BY ts", c)
