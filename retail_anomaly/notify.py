"""Automatic email alerts. Uses SMTP when configured, otherwise saves the email to outputs/email_outbox/."""
import re, smtplib, time
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from html import escape
import pandas as pd
from . import db
from .config import OUTBOX, BAND_COLORS


def digest_html(df, title="Retail Anomaly Alert"):
    rows = ""
    for r in df.sort_values("risk_score", ascending=False).head(15).itertuples():
        col = BAND_COLORS.get(r.risk_band, "#888")
        rows += (f"<tr><td>{escape(str(r.transaction_id))}</td><td>{escape(str(r.store_id))}</td><td>Rs {r.amount:,.0f}</td>"
                 f"<td style='color:{col};font-weight:bold'>{r.risk_score:.0f} {escape(str(r.risk_band))}</td>"
                 f"<td>{escape(str(r.reason_code))}</td></tr>")
    return (f"<html><body style='font-family:Arial'><h2>{escape(title)}</h2><p>{len(df)} new high-risk transaction(s) detected.</p>"
            f"<table border='1' cellpadding='6' style='border-collapse:collapse;font-size:13px'><tr style='background:#eee'>"
            f"<th>Transaction</th><th>Store</th><th>Amount</th><th>Risk</th><th>Why flagged</th></tr>{rows}</table>"
            f"<p style='color:#777'>Sent automatically by Retail Anomaly Command Centre.</p></body></html>")


def send(subject, html, settings=None, user="system"):
    s = settings or db.get_settings()
    to = [x.strip() for x in re.split(r"[;,]", s.get("email_to", "")) if x.strip()]
    if s.get("smtp_host") and to:
        try:
            msg = MIMEMultipart("alternative")
            msg["Subject"], msg["To"] = subject, ", ".join(to)
            msg["From"] = s.get("email_from") or s.get("smtp_user") or "alerts@localhost"
            msg.attach(MIMEText(re.sub("<[^>]+>", " ", html), "plain")); msg.attach(MIMEText(html, "html"))
            port = int(s.get("smtp_port") or 587)
            srv = smtplib.SMTP_SSL(s["smtp_host"], port, timeout=15) if port == 465 else smtplib.SMTP(s["smtp_host"], port, timeout=15)
            with srv:
                if port != 465 and s.get("smtp_tls", True):
                    srv.starttls()
                if s.get("smtp_user"):
                    srv.login(s["smtp_user"], s.get("smtp_password", ""))
                srv.sendmail(msg["From"], to, msg.as_string())
            db.log_email(", ".join(to), subject, "sent", "SMTP ok")
            return {"status": "sent", "detail": f"Sent to {', '.join(to)}"}
        except Exception as e:  # network/auth problems must never crash the dashboard
            db.log_email(", ".join(to), subject, "failed", repr(e))
            return {"status": "failed", "detail": f"SMTP error: {e}"}
    OUTBOX.mkdir(parents=True, exist_ok=True)
    name = time.strftime("%Y%m%d_%H%M%S_") + re.sub(r"[^A-Za-z0-9]+", "_", subject)[:40] + ".html"
    (OUTBOX / name).write_text(html, encoding="utf-8")
    db.log_email(", ".join(to) or "(no recipient set)", subject, "saved_to_outbox", f"SMTP not configured; saved {name}")
    return {"status": "saved_to_outbox", "detail": f"SMTP not configured. Email saved to outputs/email_outbox/{name}"}


def notify_new_alerts(df_new, user="system", force=False):
    """Email a digest of new Critical alerts (respects the throttle unless force=True)."""
    s = db.get_settings()
    if df_new is None or df_new.empty or (not force and not s.get("email_auto", True)):
        return None
    crit = df_new[df_new["risk_score"] >= float(s.get("email_min_risk", 75))]
    if crit.empty:
        return None
    if not force and time.time() - float(s.get("last_email_ts", 0)) < 60 * float(s.get("email_throttle_minutes", 5)):
        return None
    db.save_settings({"last_email_ts": time.time()})
    return send(f"[Retail Anomaly] {len(crit)} critical alert(s), top risk {crit['risk_score'].max():.0f}", digest_html(crit), s, user)
