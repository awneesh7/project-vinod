"""PDF, Excel and CSV report builders (all return bytes for st.download_button)."""
from html import escape
from io import BytesIO
import pandas as pd


def to_csv_bytes(df):
    return df.to_csv(index=False).encode("utf-8-sig")


def build_excel(sheets):
    """sheets: dict name -> DataFrame. Returns .xlsx bytes."""
    buf = BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        for name, df in sheets.items():
            d = df.copy()
            for c in d.columns:
                if str(d[c].dtype).startswith("datetime"):
                    d[c] = d[c].dt.strftime("%Y-%m-%d %H:%M:%S")
            d.to_excel(xw, sheet_name=name[:31], index=False)
        from openpyxl.styles import Font, PatternFill
        for ws in xw.book.worksheets:
            for cell in ws[1]:
                cell.font = Font(bold=True, color="FFFFFF"); cell.fill = PatternFill("solid", fgColor="4B3FBF")
            for col in ws.columns:
                width = max((len(str(c.value)) if c.value is not None else 0) for c in list(col)[:200])
                ws.column_dimensions[col[0].column_letter].width = min(max(width + 2, 10), 48)
            ws.freeze_panes = "A2"
    return buf.getvalue()


def _fmt(v):
    if isinstance(v, float):
        return f"{v:,.2f}"
    return str(v)[:38]


def build_pdf(title, subtitle, kpis, sections, chart=None):
    """kpis: dict label->value string. sections: list of (heading, DataFrame). chart: (title, labels, values)."""
    from reportlab.graphics.charts.barcharts import VerticalBarChart
    from reportlab.graphics.shapes import Drawing
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
    buf = BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=landscape(A4), leftMargin=1.2 * cm, rightMargin=1.2 * cm, topMargin=1.2 * cm, bottomMargin=1.2 * cm)
    st = getSampleStyleSheet()
    els = [Paragraph(escape(title), st["Title"]), Paragraph(escape(subtitle), st["Normal"]), Spacer(1, 10)]
    if kpis:
        t = Table([list(kpis.keys()), [escape(str(v)) for v in kpis.values()]])
        t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#4B3FBF")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                               ("FONTSIZE", (0, 0), (-1, 0), 8), ("FONTSIZE", (0, 1), (-1, 1), 13), ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                               ("BOX", (0, 0), (-1, -1), .5, colors.grey), ("INNERGRID", (0, 0), (-1, -1), .25, colors.lightgrey),
                               ("TOPPADDING", (0, 1), (-1, 1), 8), ("BOTTOMPADDING", (0, 1), (-1, 1), 8)]))
        els += [t, Spacer(1, 12)]
    if chart and len(chart[1]):
        els.append(Paragraph(escape(chart[0]), st["Heading3"]))
        d = Drawing(600, 170); bc = VerticalBarChart()
        bc.x, bc.y, bc.width, bc.height = 40, 25, 520, 120
        bc.data = [[float(v) for v in chart[2]]]; bc.categoryAxis.categoryNames = [str(x) for x in chart[1]]
        bc.bars[0].fillColor = colors.HexColor("#6c5ce7"); bc.categoryAxis.labels.fontSize = 7; bc.valueAxis.labels.fontSize = 7
        d.add(bc); els += [d, Spacer(1, 6)]
    for heading, df in sections:
        els.append(Paragraph(escape(heading), st["Heading3"]))
        if df is None or df.empty:
            els += [Paragraph("No data for the selected period.", st["Normal"]), Spacer(1, 8)]
            continue
        d = df.head(25).iloc[:, :9]
        data = [[escape(str(c))[:22] for c in d.columns]] + [[escape(_fmt(v)) for v in r] for r in d.itertuples(index=False)]
        t = Table(data, repeatRows=1)
        t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#4B3FBF")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                               ("FONTSIZE", (0, 0), (-1, -1), 6.5), ("GRID", (0, 0), (-1, -1), .25, colors.lightgrey),
                               ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f3f1ff")])]))
        els += [t, Spacer(1, 10)]
    doc.build(els)
    return buf.getvalue()
