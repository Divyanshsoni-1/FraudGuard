"""In-memory multi-page PDF report generator for FraudGuard using ReportLab.

Generates executive and technical fraud analytics PDFs strictly from actual
session outputs (predictions, Risk Scoring, Data Quality, Fraud Monitoring
alerts, SHAP explanations, Trend Analysis, and live evaluation metrics when
ground-truth labels exist). Never fabricates metrics, benchmarks, or dates.
"""

from __future__ import annotations

from datetime import datetime
import io
import os
import re
from typing import Any, Mapping, Sequence
from xml.sax.saxutils import escape as _xml_escape

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.pagesizes import A4, landscape  # noqa: E402
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet  # noqa: E402
from reportlab.lib.units import inch  # noqa: E402
from reportlab.pdfgen import canvas as pdf_canvas  # noqa: E402
from reportlab.platypus import (  # noqa: E402
    BaseDocTemplate,
    Frame,
    Image,
    KeepTogether,
    NextPageTemplate,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from core.monitoring import compute_monitoring_kpis
from core.trend_analysis import (
    analyze_transaction_trends,
    detect_amount_column,
)

REPORT_SECTIONS: tuple[str, ...] = (
    "Executive Summary",
    "Data Quality Report",
    "Risk Analysis",
    "Fraud Monitoring Report",
    "Explainable AI Report",
    "Transaction Trend Report",
    "Model Performance",
)

# Color palette aligned with FraudGuard identity & print readability
_NAVY = colors.HexColor("#0F172A")
_CHARCOAL = colors.HexColor("#1E293B")
_SLATE = colors.HexColor("#475569")
_MUTED = colors.HexColor("#64748B")
_CORAL = colors.HexColor("#FF5A5F")
_CRIMSON = colors.HexColor("#E11D48")
_EMERALD = colors.HexColor("#10B981")
_AMBER = colors.HexColor("#F59E0B")
_BG_TINT = colors.HexColor("#F8FAFC")
_BG_ALT = colors.HexColor("#F1F5F9")
_BORDER = colors.HexColor("#CBD5E1")
_COVER_DARK = colors.HexColor("#07080D")


_XML_ENTITIES = {'"': "&quot;", "'": "&apos;"}


def escape_pdf_text(value: Any) -> str:
    """Escape user-controlled text for ReportLab mini-XML Paragraph parsing."""
    if value is None:
        return ""
    return _xml_escape(str(value), entities=_XML_ENTITIES)


def sanitize_pdf_filename(filename: str | None, default: str = "FraudGuard_Analytics_Report") -> str:
    """Sanitize a user-provided filename into a safe .pdf basename without path traversal."""
    raw = str(filename or "").strip()
    if not raw:
        raw = default
    # Strip directory components across POSIX & Windows separators.
    raw = raw.replace("\\", "/").split("/")[-1]
    if raw.lower().endswith(".pdf"):
        raw = raw[:-4]
    # Replace unsafe filesystem characters with underscores and collapse repeats.
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", raw).strip("._-")
    if not cleaned:
        cleaned = default
    cleaned = cleaned[:100]
    return f"{cleaned}.pdf"


def compute_batch_model_evaluation(
    raw_data: pd.DataFrame | None,
    results_df: pd.DataFrame | None,
    raw_probabilities: Sequence[float] | np.ndarray | None,
) -> dict[str, Any] | None:
    """Compute live evaluation metrics ONLY if binary ground-truth labels exist in raw_data.

    Returns None when ground-truth labels are absent or single-class so no
    hardcoded benchmark numbers are ever substituted.
    """
    if (
        raw_data is None
        or raw_data.empty
        or results_df is None
        or results_df.empty
        or raw_probabilities is None
        or len(raw_data) != len(results_df)
        or len(raw_probabilities) != len(results_df)
    ):
        return None

    lower_lookup = {str(c).strip().lower(): str(c) for c in raw_data.columns}
    target_col = None
    for candidate in ("class", "isfraud", "fraud", "is_fraud", "fraud_bool", "label"):
        if candidate in lower_lookup:
            target_col = lower_lookup[candidate]
            break
    if target_col is None:
        return None

    y_raw = pd.to_numeric(raw_data[target_col], errors="coerce")
    if y_raw.isna().any():
        return None
    unique_vals = set(y_raw.astype(int).unique().tolist())
    if not unique_vals.issubset({0, 1}) or len(unique_vals) < 2:
        return None

    y_true = y_raw.astype(int).to_numpy()
    y_pred = (results_df["Prediction"] == "Fraud").astype(int).to_numpy()
    probs = np.asarray(raw_probabilities, dtype="float64")

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return {
        "target_column": target_col,
        "sample_count": int(len(y_true)),
        "accuracy_pct": round(float(accuracy_score(y_true, y_pred)) * 100.0, 2),
        "precision_pct": round(float(precision_score(y_true, y_pred, zero_division=0)) * 100.0, 2),
        "recall_pct": round(float(recall_score(y_true, y_pred, zero_division=0)) * 100.0, 2),
        "f1_pct": round(float(f1_score(y_true, y_pred, zero_division=0)) * 100.0, 2),
        "roc_auc_pct": round(float(roc_auc_score(y_true, probs)) * 100.0, 2),
        "confusion_matrix": cm.tolist(),
    }


def build_report_preview_summary(
    *,
    results_df: pd.DataFrame | None,
    dq_report: dict[str, Any] | None = None,
    alerts_df: pd.DataFrame | None = None,
    threshold: float = 0.3,
    dataset_filename: str | None = None,
    global_shap: dict[str, Any] | None = None,
    model_eval: dict[str, Any] | None = None,
    dataset_type_label: str | None = None,
) -> dict[str, Any]:
    """Compute a factual preview dictionary reflecting exactly what the PDF will contain."""
    has_tx = results_df is not None and not results_df.empty
    total_tx = int(len(results_df)) if has_tx else 0
    fraud_cnt = int((results_df["Prediction"] == "Fraud").sum()) if has_tx else 0
    normal_cnt = int((results_df["Prediction"] == "Normal").sum()) if has_tx else 0
    fraud_pct = round((fraud_cnt / total_tx) * 100.0, 2) if total_tx > 0 else 0.0
    avg_prob = round(float(results_df["Fraud Probability (%)"].mean()), 2) if has_tx else 0.0
    avg_risk = round(float(results_df["Risk Score (0-100)"].mean()), 2) if has_tx else 0.0

    cat_counts = (
        {
            cat: int((results_df["Risk Category"] == cat).sum())
            for cat in ("Critical", "High", "Medium", "Low")
        }
        if has_tx
        else {"Critical": 0, "High": 0, "Medium": 0, "Low": 0}
    )

    alert_kpis = compute_monitoring_kpis(results_df, alerts_df)

    default_scope = (
        "Automated Fraud Screening Pipeline"
        if has_tx
        else "Universal Data Quality Inspection"
    )

    return {
        "dataset_filename": dataset_filename or "Not specified",
        "dataset_type_label": dataset_type_label or default_scope,
        "threshold": float(threshold),
        "has_transactions": has_tx,
        "is_universal_only": not has_tx,
        "total_transactions": total_tx,
        "fraud_count": fraud_cnt,
        "normal_count": normal_cnt,
        "fraud_percentage": fraud_pct,
        "avg_probability": avg_prob,
        "avg_risk_score": avg_risk,
        "risk_categories": cat_counts,
        "has_data_quality": dq_report is not None,
        "data_quality_score": dq_report.get("data_quality_score") if dq_report else None,
        "has_alerts": alerts_df is not None and not alerts_df.empty,
        "alert_kpis": alert_kpis,
        "has_shap": global_shap is not None,
        "has_model_eval": model_eval is not None,
    }


class _NumberedCanvas(pdf_canvas.Canvas):
    """Two-pass canvas that renders exact 'Page X of Y' footers on non-cover pages."""

    def __init__(self, *args, generated_at: str = "", **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states: list[dict[str, Any]] = []
        self._generated_at = generated_at

    def showPage(self) -> None:
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self) -> None:
        total_pages = len(self._saved_page_states)
        for idx, state in enumerate(self._saved_page_states, start=1):
            self.__dict__.update(state)
            if idx > 1:
                self._draw_header_footer(idx, total_pages)
            super().showPage()
        super().save()

    def _draw_header_footer(self, page_num: int, total_pages: int) -> None:
        width, height = self._pagesize
        self.saveState()
        # Top subtle header rule
        self.setStrokeColor(_BORDER)
        self.setLineWidth(0.6)
        self.line(0.6 * inch, height - 0.52 * inch, width - 0.6 * inch, height - 0.52 * inch)
        self.setFont("Helvetica-Bold", 8.5)
        self.setFillColor(_NAVY)
        self.drawString(0.6 * inch, height - 0.42 * inch, "FraudGuard")
        self.setFont("Helvetica", 8.0)
        self.setFillColor(_MUTED)
        self.drawRightString(
            width - 0.6 * inch,
            height - 0.42 * inch,
            "Fraud Analytics & Security Report",
        )

        # Bottom footer rule & page numbering
        self.line(0.6 * inch, 0.55 * inch, width - 0.6 * inch, 0.55 * inch)
        self.setFont("Helvetica", 8.0)
        self.setFillColor(_MUTED)
        self.drawString(
            0.6 * inch,
            0.38 * inch,
            f"FraudGuard Report · Generated {self._generated_at}",
        )
        self.drawRightString(
            width - 0.6 * inch,
            0.38 * inch,
            f"Page {page_num} of {total_pages}",
        )
        self.restoreState()


def _styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "section": ParagraphStyle(
            "FGSection",
            parent=base["Heading1"],
            fontName="Helvetica-Bold",
            fontSize=15,
            leading=19,
            textColor=_NAVY,
            spaceBefore=6,
            spaceAfter=6,
        ),
        "subsection": ParagraphStyle(
            "FGSubSection",
            parent=base["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=11.5,
            leading=15,
            textColor=_CHARCOAL,
            spaceBefore=10,
            spaceAfter=4,
        ),
        "body": ParagraphStyle(
            "FGBody",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=9.3,
            leading=13.2,
            textColor=_CHARCOAL,
            spaceAfter=5,
        ),
        "muted": ParagraphStyle(
            "FGMuted",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=8.4,
            leading=11.8,
            textColor=_SLATE,
            spaceAfter=5,
        ),
        "cell": ParagraphStyle(
            "FGCell",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=8.0,
            leading=10.5,
            textColor=_CHARCOAL,
        ),
        "cell_bold": ParagraphStyle(
            "FGCellBold",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=8.0,
            leading=10.5,
            textColor=colors.white,
        ),
        "cover_kicker": ParagraphStyle(
            "FGCoverKicker",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=9.5,
            leading=12,
            textColor=_CORAL,
            spaceAfter=8,
        ),
        "cover_title": ParagraphStyle(
            "FGCoverTitle",
            parent=base["Title"],
            fontName="Helvetica-Bold",
            fontSize=28,
            leading=34,
            textColor=colors.white,
            spaceAfter=10,
        ),
        "cover_sub": ParagraphStyle(
            "FGCoverSub",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=11.5,
            leading=16,
            textColor=colors.HexColor("#CBD5E1"),
            spaceAfter=18,
        ),
    }


def _section_banner(title: str, st_map: dict[str, ParagraphStyle], width: float) -> Table:
    """Render a crisp dark-navy section header with a coral left accent stripe."""
    tbl = Table([[Paragraph(escape_pdf_text(title), st_map["section"])]], colWidths=[width])
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), _BG_TINT),
                ("LINEBEFORE", (0, 0), (0, -1), 3.5, _CORAL),
                ("LINEBELOW", (0, 0), (-1, -1), 0.5, _BORDER),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    return tbl


def _styled_table(
    headers: list[str],
    rows: list[list[Any]],
    col_widths: list[float],
    st_map: dict[str, ParagraphStyle],
    *,
    repeat_header: bool = True,
) -> Table:
    """Create a clean financial report table with wrapping Paragraphs to prevent clipping."""
    data = [[Paragraph(escape_pdf_text(h), st_map["cell_bold"]) for h in headers]]
    for row in rows:
        data.append([Paragraph(escape_pdf_text(cell), st_map["cell"]) for cell in row])

    tbl = Table(data, colWidths=col_widths, repeatRows=1 if repeat_header else 0)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), _NAVY),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, _BG_ALT]),
                ("GRID", (0, 0), (-1, -1), 0.4, _BORDER),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return tbl


def _fig_to_rl_image(fig: plt.Figure, width_in: float, height_in: float) -> Image:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return Image(buf, width=width_in * inch, height=height_in * inch)


def _render_bar_chart(
    labels: list[str],
    values: list[float],
    title: str,
    ylabel: str,
    bar_colors: list[str] | str = "#FF5A5F",
    *,
    horizontal: bool = False,
    width_in: float = 6.2,
    height_in: float = 2.6,
) -> Image:
    fig, ax = plt.subplots(figsize=(width_in, height_in))
    if horizontal:
        y_pos = np.arange(len(labels))
        ax.barh(y_pos, values, color=bar_colors)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel(ylabel, fontsize=8.5, color="#334155")
        ax.axvline(0.0, color="#94A3B8", linewidth=0.8) if any(v < 0 for v in values) else None
    else:
        x_pos = np.arange(len(labels))
        ax.bar(x_pos, values, color=bar_colors, width=0.58)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(labels, fontsize=8, rotation=20 if len(labels) > 4 else 0, ha="right" if len(labels) > 4 else "center")
        ax.set_ylabel(ylabel, fontsize=8.5, color="#334155")
    ax.set_title(title, fontsize=10, fontweight="bold", color="#0F172A", pad=8)
    ax.grid(axis="x" if horizontal else "y", linestyle="--", alpha=0.35, color="#CBD5E1")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return _fig_to_rl_image(fig, width_in, height_in)


def _render_trend_chart(trend_df: pd.DataFrame, axis_label: str) -> Image:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 2.7))
    x = np.arange(len(trend_df))
    labels = [str(p) for p in trend_df["Period"]]

    ax1.bar(x - 0.18, trend_df["Predicted Normal"], width=0.36, color="#10B981", label="Predicted Normal")
    ax1.bar(x + 0.18, trend_df["Predicted Fraud"], width=0.36, color="#FF5A5F", label="Predicted Fraud")
    ax1.set_title("Predicted Fraud vs. Normal Volume", fontsize=9.5, fontweight="bold", color="#0F172A")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=6.5, rotation=32, ha="right")
    ax1.set_ylabel("Transactions", fontsize=8)
    ax1.legend(fontsize=7.5, frameon=False)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    ax2.plot(x, trend_df["Fraud Rate (%)"], marker="o", color="#E11D48", linewidth=2.0)
    ax2.fill_between(x, trend_df["Fraud Rate (%)"], color="#FF5A5F", alpha=0.14)
    ax2.set_title(f"Predicted Fraud Rate (%) · {axis_label}", fontsize=9.5, fontweight="bold", color="#0F172A")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=6.5, rotation=32, ha="right")
    ax2.set_ylabel("Fraud Rate (%)", fontsize=8)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout()
    return _fig_to_rl_image(fig, 8.8, 2.7)


def _draw_cover_bg(canvas_obj: pdf_canvas.Canvas, doc: BaseDocTemplate) -> None:
    """Paint dark obsidian cover card backdrop with coral accent strip."""
    w, h = doc.pagesize
    canvas_obj.saveState()
    canvas_obj.setFillColor(_COVER_DARK)
    canvas_obj.rect(0, 0, w, h, stroke=0, fill=1)
    canvas_obj.setFillColor(_CORAL)
    canvas_obj.rect(0, h - 0.22 * inch, w, 0.22 * inch, stroke=0, fill=1)
    canvas_obj.setFillColor(_CRIMSON)
    canvas_obj.rect(0.75 * inch, h - 4.25 * inch, 1.3 * inch, 0.06 * inch, stroke=0, fill=1)
    canvas_obj.restoreState()


def generate_pdf_report(
    *,
    results_df: pd.DataFrame | None,
    dq_report: dict[str, Any] | None = None,
    alerts_df: pd.DataFrame | None = None,
    global_shap: dict[str, Any] | None = None,
    local_shap: dict[str, Any] | None = None,
    selected_tx_id: int | None = None,
    model_info: Mapping[str, Any] | None = None,
    model_eval: dict[str, Any] | None = None,
    threshold: float = 0.3,
    dataset_filename: str | None = None,
    selected_sections: Sequence[str] | None = None,
    generated_at: datetime | None = None,
    dataset_type_label: str | None = None,
) -> bytes:
    """Generate a multi-page FraudGuard PDF report in memory and return PDF bytes."""
    has_tx = results_df is not None and not results_df.empty
    has_dq = dq_report is not None
    if not has_tx and not has_dq:
        raise ValueError(
            "Cannot generate an empty PDF report: analyse transactions or run Data Quality analysis first."
        )

    sections = list(selected_sections) if selected_sections is not None else list(REPORT_SECTIONS)
    valid_sections = [s for s in sections if s in REPORT_SECTIONS]
    if not valid_sections:
        raise ValueError("Select at least one valid report section before generating the PDF.")

    ts = generated_at or datetime.now()
    ts_str = ts.strftime("%Y-%m-%d %H:%M:%S")
    preview = build_report_preview_summary(
        results_df=results_df,
        dq_report=dq_report,
        alerts_df=alerts_df,
        threshold=threshold,
        dataset_filename=dataset_filename,
        global_shap=global_shap,
        model_eval=model_eval,
        dataset_type_label=dataset_type_label,
    )

    st_map = _styles()
    buf = io.BytesIO()
    pw, ph = A4
    lw, lh = landscape(A4)
    portrait_w = pw - 1.2 * inch
    landscape_w = lw - 1.2 * inch

    doc = BaseDocTemplate(buf, pagesize=A4, title="FraudGuard Analytics Report", author="FraudGuard")
    doc.addPageTemplates(
        [
            PageTemplate(
                id="Cover",
                frames=[Frame(0.75 * inch, 0.75 * inch, pw - 1.5 * inch, ph - 1.6 * inch, id="cover_frame")],
                onPage=_draw_cover_bg,
            ),
            PageTemplate(
                id="Portrait",
                frames=[Frame(0.6 * inch, 0.72 * inch, pw - 1.2 * inch, ph - 1.42 * inch, id="portrait_frame")],
            ),
            PageTemplate(
                id="Landscape",
                pagesize=landscape(A4),
                frames=[Frame(0.6 * inch, 0.72 * inch, lw - 1.2 * inch, lh - 1.42 * inch, id="landscape_frame")],
            ),
        ]
    )

    story: list[Any] = []

    # -------- COVER PAGE --------
    story.append(Spacer(1, 0.9 * inch))
    story.append(Paragraph("FRAUDGUARD · FINANCIAL SECURITY ANALYTICS", st_map["cover_kicker"]))
    story.append(Paragraph("FraudGuard Executive<br/>Analytics Report", st_map["cover_title"]))
    story.append(
        Paragraph(
            "Comprehensive batch transaction screening, structural data quality audit, "
            "risk scoring, alert triage, SHAP model explainability, and sequential trend diagnostics.",
            st_map["cover_sub"],
        )
    )
    story.append(Spacer(1, 0.6 * inch))

    if has_tx:
        cover_meta_rows = [
            ["Generated At", ts_str],
            ["Analysis Scope", preview["dataset_type_label"]],
            ["Dataset Filename", preview["dataset_filename"]],
            ["Analysed Transactions", f"{preview['total_transactions']:,}"],
            ["Predicted Fraud Cases", f"{preview['fraud_count']:,} ({preview['fraud_percentage']:.2f}%)"],
            ["Active Threshold", f"{threshold:.2f} ({threshold * 100:.0f}%)"],
            ["Included Sections", ", ".join(valid_sections)],
        ]
    else:
        dq_rows_cnt = int(dq_report.get("total_rows", 0)) if dq_report else 0
        dq_cols_cnt = int(dq_report.get("total_columns", 0)) if dq_report else 0
        dq_score_txt = (
            f"{float(dq_report['data_quality_score']):.2f} / 100"
            if dq_report and dq_report.get("data_quality_score") is not None
            else "Unavailable"
        )
        cover_meta_rows = [
            ["Generated At", ts_str],
            ["Analysis Scope", preview["dataset_type_label"]],
            ["Dataset Filename", preview["dataset_filename"]],
            ["Inspected Records", f"{dq_rows_cnt:,} rows · {dq_cols_cnt:,} columns"],
            ["Data Quality Score", dq_score_txt],
            ["Fraud Screening", "Not Applied (Universal Diagnostics Only)"],
            ["Included Sections", ", ".join(valid_sections)],
        ]
    cover_tbl = Table(
        [
            [
                Paragraph(
                    f"<b>{escape_pdf_text(k)}</b>",
                    ParagraphStyle("CK", fontName="Helvetica-Bold", fontSize=9, textColor=_CORAL),
                ),
                Paragraph(
                    escape_pdf_text(v),
                    ParagraphStyle("CV", fontName="Helvetica", fontSize=9, textColor=colors.white),
                ),
            ]
            for k, v in cover_meta_rows
        ],
        colWidths=[2.0 * inch, portrait_w - 2.3 * inch],
    )
    cover_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#11131C")),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#27272A")),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ]
        )
    )
    story.append(cover_tbl)
    story.append(NextPageTemplate("Portrait"))
    story.append(PageBreak())

    # -------- 1. EXECUTIVE SUMMARY --------
    if "Executive Summary" in valid_sections:
        story.append(_section_banner("Executive Summary", st_map, portrait_w))
        story.append(Spacer(1, 8))
        if has_tx:
            exec_rows = [
                ["Report Generation Time", ts_str, "Dataset Filename", preview["dataset_filename"]],
                ["Analysed Transactions", f"{preview['total_transactions']:,}", "Classification Threshold", f"{threshold:.2f}"],
                ["Predicted Fraud Count", f"{preview['fraud_count']:,} ({preview['fraud_percentage']:.2f}%)", "Predicted Normal Count", f"{preview['normal_count']:,}"],
                ["Avg Model Fraud Probability", f"{preview['avg_probability']:.2f}%", "Avg Composite Risk Score", f"{preview['avg_risk_score']:.2f} / 100"],
                ["Critical Risk Count (85–100)", f"{preview['risk_categories']['Critical']:,}", "High Risk Count (65–84.99)", f"{preview['risk_categories']['High']:,}"],
                ["Medium Risk Count (30–64.99)", f"{preview['risk_categories']['Medium']:,}", "Low Risk Count (0–29.99)", f"{preview['risk_categories']['Low']:,}"],
            ]
            story.append(
                _styled_table(
                    ["Metric", "Value", "Metric", "Value"],
                    [
                        ["Report Generation Time", ts_str, "Analysis Scope", preview["dataset_type_label"]],
                        *exec_rows[1:],
                    ],
                    [1.85 * inch, 1.78 * inch, 1.85 * inch, portrait_w - 5.48 * inch],
                    st_map,
                )
            )
            story.append(Spacer(1, 8))
            story.append(
                Paragraph(
                    "Note: All figures above reflect analysed session results for the uploaded batch. "
                    "Predicted Fraud indicates model classifications at the active threshold, separate from confirmed fraud outcomes.",
                    st_map["muted"],
                )
            )
        else:
            dq_rows_cnt = int(dq_report.get("total_rows", 0)) if dq_report else 0
            dq_cols_cnt = int(dq_report.get("total_columns", 0)) if dq_report else 0
            dq_score_txt = (
                f"{float(dq_report['data_quality_score']):.2f} / 100"
                if dq_report and dq_report.get("data_quality_score") is not None
                else "Unavailable"
            )
            dq_missing_txt = (
                f"{int(dq_report.get('total_missing_cells', 0)):,} ({float(dq_report.get('overall_missing_percentage', 0.0)):.2f}%)"
                if dq_report
                else "N/A"
            )
            dq_dup_txt = (
                f"{int(dq_report.get('duplicate_rows', 0)):,} ({float(dq_report.get('duplicate_percentage', 0.0)):.2f}%)"
                if dq_report
                else "N/A"
            )
            story.append(
                _styled_table(
                    ["Metric", "Value", "Metric", "Value"],
                    [
                        ["Report Generation Time", ts_str, "Analysis Scope", preview["dataset_type_label"]],
                        ["Dataset Filename", preview["dataset_filename"], "Fraud Screening Status", "Not Applied (Diagnostics Only)"],
                        ["Inspected Rows / Columns", f"{dq_rows_cnt:,} / {dq_cols_cnt:,}", "Data Quality Score", dq_score_txt],
                        ["Missing Cells", dq_missing_txt, "Duplicate Rows", dq_dup_txt],
                    ],
                    [1.85 * inch, 1.78 * inch, 1.85 * inch, portrait_w - 5.48 * inch],
                    st_map,
                )
            )
            story.append(Spacer(1, 8))
            story.append(
                Paragraph(
                    "Universal Data Quality inspection completed. No automated fraud screening predictions or synthetic risk scores "
                    "were generated because this dataset does not match a verified fraud screening schema.",
                    st_map["body"],
                )
            )
        story.append(Spacer(1, 10))

    # -------- 2. DATA QUALITY REPORT --------
    if "Data Quality Report" in valid_sections:
        story.append(_section_banner("Data Quality Report", st_map, portrait_w))
        story.append(Spacer(1, 8))
        if dq_report is None:
            story.append(
                Paragraph(
                    "Data Quality diagnostics are unavailable for this report because no CSV has been "
                    "analysed on the Data Quality page in the active session.",
                    st_map["muted"],
                )
            )
        else:
            dq_rows = [
                ["Data Quality Score", f"{dq_report['data_quality_score']:.2f} / 100", "Total Rows / Columns", f"{dq_report['total_rows']:,} / {dq_report['total_columns']:,}"],
                ["Missing Cells", f"{dq_report['total_missing_cells']:,} ({dq_report['overall_missing_percentage']:.2f}%)", "Duplicate Rows", f"{dq_report['duplicate_rows']:,} ({dq_report['duplicate_percentage']:.2f}%)"],
                ["Empty Columns", ", ".join(dq_report["empty_columns"]) or "None", "Constant Columns", ", ".join(dq_report["constant_columns"]) or "None"],
            ]
            story.append(
                _styled_table(
                    ["Quality Metric", "Result", "Quality Metric", "Result"],
                    dq_rows,
                    [1.65 * inch, 1.98 * inch, 1.65 * inch, portrait_w - 5.28 * inch],
                    st_map,
                )
            )
            story.append(Spacer(1, 6))
            bd = dq_report["quality_score_breakdown"]
            bd_rows = [
                ["Missingness Penalty (max 35)", f"{bd['missing_penalty']:.2f}"],
                ["Duplicate Rows Penalty (max 20)", f"{bd['duplicate_penalty']:.2f}"],
                ["Empty Columns Penalty (max 20)", f"{bd['empty_columns_penalty']:.2f}"],
                ["Constant Columns Penalty (max 15)", f"{bd['constant_columns_penalty']:.2f}"],
                ["IQR Outlier Penalty (max 10)", f"{bd['outlier_penalty']:.2f}"],
            ]
            story.append(_styled_table(["Score Penalty Component", "Points Deducted"], bd_rows, [4.2 * inch, portrait_w - 4.2 * inch], st_map))

            iqr_hits = sorted(
                [(c, info["outlier_count"], info["outlier_percentage"]) for c, info in dq_report["iqr_outliers"].items() if info["outlier_count"] > 0],
                key=lambda x: x[1],
                reverse=True,
            )[:8]
            if iqr_hits:
                story.append(Paragraph("Top Columns with Potential IQR Outliers", st_map["subsection"]))
                story.append(
                    _styled_table(
                        ["Column", "IQR Outlier Count", "Outlier Rate (%)"],
                        [[c, f"{cnt:,}", f"{pct:.2f}%"] for c, cnt, pct in iqr_hits],
                        [2.8 * inch, 2.2 * inch, portrait_w - 5.0 * inch],
                        st_map,
                    )
                )
            story.append(Paragraph(escape_pdf_text(dq_report.get("score_disclaimer", "")), st_map["muted"]))
        story.append(Spacer(1, 10))

    # -------- 3. RISK ANALYSIS --------
    if "Risk Analysis" in valid_sections:
        if not has_tx:
            story.append(
                KeepTogether(
                    [
                        _section_banner("Risk Analysis", st_map, portrait_w),
                        Spacer(1, 8),
                        Paragraph("Transaction risk analysis is unavailable until transactions are analysed.", st_map["muted"]),
                    ]
                )
            )
        else:
            scores = results_df["Risk Score (0-100)"]
            stat_rows = [
                ["Mean Risk Score", f"{float(scores.mean()):.2f}", "Median Risk Score", f"{float(scores.median()):.2f}"],
                ["Max Risk Score", f"{float(scores.max()):.2f}", "Min Risk Score", f"{float(scores.min()):.2f}"],
                ["Critical (85–100)", f"{preview['risk_categories']['Critical']:,}", "High (65–84.99)", f"{preview['risk_categories']['High']:,}"],
                ["Medium (30–64.99)", f"{preview['risk_categories']['Medium']:,}", "Low (0–29.99)", f"{preview['risk_categories']['Low']:,}"],
            ]
            story.append(
                KeepTogether(
                    [
                        _section_banner("Risk Analysis", st_map, portrait_w),
                        Spacer(1, 8),
                        _styled_table(
                            ["Risk Statistic", "Value", "Risk Statistic", "Value"],
                            stat_rows,
                            [1.85 * inch, 1.78 * inch, 1.85 * inch, portrait_w - 5.48 * inch],
                            st_map,
                        ),
                    ]
                )
            )
            story.append(Spacer(1, 8))
            cats = ["Low", "Medium", "High", "Critical"]
            cat_vals = [preview["risk_categories"][c] for c in cats]
            story.append(
                _render_bar_chart(
                    cats,
                    cat_vals,
                    "Four-Category Risk Distribution",
                    "Transactions",
                    bar_colors=["#10B981", "#F59E0B", "#FF5A5F", "#E11D48"],
                    width_in=6.2,
                    height_in=2.3,
                )
            )

            # Switch briefly to Landscape for the wide Highest-Risk Transactions table
            top_risk = results_df.sort_values(
                by=["Risk Score (0-100)", "Fraud Probability (%)"], ascending=[False, False]
            ).head(10)
            story.append(NextPageTemplate("Landscape"))
            story.append(PageBreak())
            story.append(_section_banner("Risk Analysis · Highest-Risk Transactions (Top 10)", st_map, landscape_w))
            story.append(Spacer(1, 8))
            amt_col_risk = detect_amount_column(results_df)
            top_rows = [
                [
                    int(r["Transaction ID"]),
                    str(r["Prediction"]),
                    f"{float(r['Fraud Probability (%)']):.2f}%",
                    f"{float(r['Risk Score (0-100)']):.2f}",
                    str(r["Risk Category"]),
                    (
                        f"{float(r[amt_col_risk]):,.2f}"
                        if amt_col_risk is not None and pd.notna(pd.to_numeric(r.get(amt_col_risk), errors="coerce"))
                        else "N/A"
                    ),
                    str(r.get("Active Indicators", "N/A")),
                    str(r.get("Risk Factors", ""))[:110],
                ]
                for _, r in top_risk.iterrows()
            ]
            story.append(
                _styled_table(
                    ["Tx ID", "Prediction", "Model Prob", "Risk Score", "Category", "Amount", "Active Indicators", "Risk Factors Summary"],
                    top_rows,
                    [0.55 * inch, 0.8 * inch, 0.85 * inch, 0.8 * inch, 0.8 * inch, 0.85 * inch, 1.45 * inch, landscape_w - 6.1 * inch],
                    st_map,
                )
            )
            story.append(NextPageTemplate("Portrait"))
            story.append(PageBreak())

    # -------- 4. FRAUD MONITORING REPORT --------
    if "Fraud Monitoring Report" in valid_sections:
        story.append(_section_banner("Fraud Monitoring Report", st_map, portrait_w))
        story.append(Spacer(1, 8))
        if alerts_df is None or alerts_df.empty:
            story.append(
                Paragraph(
                    "No monitoring alerts were present for the active session (either no transactions have been "
                    "analysed or all transactions were Low-risk Normal).",
                    st_map["muted"],
                )
            )
        else:
            ak = preview["alert_kpis"]
            mon_rows = [
                ["Total Alerts", f"{ak['total_alerts']:,}", "Critical Alerts", f"{ak['critical_alerts']:,}"],
                ["High Alerts", f"{ak['high_alerts']:,}", "Under Review Alerts", f"{ak['under_review']:,}"],
                ["Resolved Alerts", f"{ak['resolved_alerts']:,}", "Monitored Transactions", f"{ak['total_transactions_monitored']:,}"],
            ]
            story.append(_styled_table(["Monitoring Metric", "Count", "Monitoring Metric", "Count"], mon_rows, [1.85 * inch, 1.78 * inch, 1.85 * inch, portrait_w - 5.48 * inch], st_map))
            story.append(Spacer(1, 8))

            sev_labels = ["Critical", "High", "Watch"]
            sev_vals = [int((alerts_df["Severity"] == s).sum()) for s in sev_labels]
            story.append(
                _render_bar_chart(
                    sev_labels,
                    sev_vals,
                    "Alert Severity Distribution",
                    "Alerts",
                    bar_colors=["#E11D48", "#FF5A5F", "#F59E0B"],
                    width_in=5.8,
                    height_in=2.1,
                )
            )
            story.append(Spacer(1, 6))

            status_labels = [
                "New",
                "Under Review",
                "Escalated",
                "Resolved – Confirmed Fraud",
                "Resolved – Legitimate",
            ]
            status_vals = [int((alerts_df["Alert Status"] == s).sum()) for s in status_labels]
            story.append(
                _render_bar_chart(
                    status_labels,
                    status_vals,
                    "Alert Status Distribution",
                    "Alerts",
                    bar_colors=["#FB7185", "#F59E0B", "#E11D48", "#10B981", "#34D399"],
                    horizontal=True,
                    width_in=6.2,
                    height_in=2.2,
                )
            )
        story.append(Spacer(1, 10))

    # -------- 5. EXPLAINABLE AI REPORT --------
    if "Explainable AI Report" in valid_sections:
        story.append(_section_banner("Explainable AI (SHAP) Report", st_map, portrait_w))
        story.append(Spacer(1, 8))
        if global_shap is None:
            story.append(
                Paragraph(
                    "Genuine SHAP values are unavailable for this report (either SHAP is not installed, "
                    "transactions have not been analysed, or SHAP computation failed).",
                    st_map["muted"],
                )
            )
        else:
            imp_df = global_shap["importance_df"].head(10)
            shap_features = [str(f) for f in global_shap.get("features", [])]
            has_pca_features = any(f.startswith("V") and f[1:].isdigit() for f in shap_features)
            feature_space_note = (
                "Components V1–V28 represent anonymized PCA transformations, not named business attributes."
                if has_pca_features
                else "Features represent deterministic domain & balance-engineering attributes from the active pipeline."
            )
            story.append(
                Paragraph(
                    f"Global SHAP importance computed via TreeExplainer across {global_shap['evaluated_rows']:,} "
                    f"analysed transactions (Fraud class index {global_shap['fraud_class_index']}, base value {global_shap['base_value']:.4f}). "
                    f"{feature_space_note}",
                    st_map["body"],
                )
            )
            story.append(
                _render_bar_chart(
                    imp_df["Feature"].tolist(),
                    [float(v) for v in imp_df["Mean |SHAP|"]],
                    "Global SHAP Feature Importance (Top 10)",
                    "Mean |SHAP Value|",
                    bar_colors="#FF5A5F",
                    horizontal=True,
                    width_in=6.2,
                    height_in=2.7,
                )
            )

            if local_shap is not None and selected_tx_id is not None and has_tx:
                tx_match = results_df[results_df["Transaction ID"] == int(selected_tx_id)]
                if not tx_match.empty:
                    tx_row = tx_match.iloc[0]
                    story.append(Paragraph(f"Selected Transaction Explanation (#{int(selected_tx_id)})", st_map["subsection"]))
                    ctx_rows = [
                        ["Model Fraud Probability", f"{float(tx_row['Fraud Probability (%)']):.2f}%", "Prediction", str(tx_row["Prediction"])],
                        ["Risk Score (0–100)", f"{float(tx_row['Risk Score (0-100)']):.2f}", "Risk Category", str(tx_row["Risk Category"])],
                        ["SHAP Base Value", f"{local_shap['base_value']:.4f}", "Net SHAP Shift", f"{local_shap['net_shap_shift']:+.4f}"],
                    ]
                    story.append(_styled_table(["Context Field", "Value", "Context Field", "Value"], ctx_rows, [1.85 * inch, 1.78 * inch, 1.85 * inch, portrait_w - 5.48 * inch], st_map))
                    story.append(Spacer(1, 6))
                    story.append(Paragraph(escape_pdf_text(local_shap["summary_text"]), st_map["body"]))

                    top_local = local_shap["contributions_df"].head(8)
                    local_vals = [float(v) for v in top_local["SHAP Value"]]
                    local_colors = ["#FF5A5F" if v > 0 else "#10B981" for v in local_vals]
                    story.append(
                        _render_bar_chart(
                            top_local["Feature"].tolist(),
                            local_vals,
                            f"Transaction #{int(selected_tx_id)} Local SHAP Contributors (+ Towards Fraud / - Towards Normal)",
                            "SHAP Contribution",
                            bar_colors=local_colors,
                            horizontal=True,
                            width_in=6.2,
                            height_in=2.4,
                        )
                    )
        story.append(Spacer(1, 10))

    # -------- 6. TRANSACTION TREND REPORT --------
    if "Transaction Trend Report" in valid_sections:
        story.append(_section_banner("Transaction Trend Report", st_map, portrait_w))
        story.append(Spacer(1, 8))
        if not has_tx:
            story.append(Paragraph("Transaction trend analytics require analysed transaction data.", st_map["muted"]))
        else:
            trend_bundle = analyze_transaction_trends(results_df, num_bins=8)
            tspec = trend_bundle["temporal_spec"]
            type_col = trend_bundle["type_column"]
            tdf = trend_bundle["trend_df"]
            typdf = trend_bundle["type_df"]
            insights = trend_bundle["insights"]

            for line in insights:
                story.append(Paragraph(f"• {escape_pdf_text(line)}", st_map["body"]))

            if not tspec.has_trend or tdf.empty:
                story.append(
                    Paragraph(
                        escape_pdf_text(
                            tspec.reason or "No valid multi-period temporal field available for sequential trend charting."
                        ),
                        st_map["muted"],
                    )
                )
            else:
                story.append(NextPageTemplate("Landscape"))
                story.append(PageBreak())
                story.append(_section_banner(f"Transaction Trend Report · {tspec.axis_label}", st_map, landscape_w))
                story.append(Spacer(1, 6))
                story.append(_render_trend_chart(tdf, tspec.axis_label))
                story.append(Spacer(1, 8))

                t_rows = [
                    [
                        str(r["Period"]),
                        f"{int(r['Total Volume']):,}",
                        f"{int(r['Predicted Fraud']):,}",
                        f"{float(r['Fraud Rate (%)']):.2f}%",
                        f"{float(r['Avg Amount']):,.2f}" if pd.notna(r["Avg Amount"]) else "N/A",
                        f"{float(r['Avg Risk Score']):.2f}" if pd.notna(r["Avg Risk Score"]) else "N/A",
                        f"{int(r['Critical']):,} / {int(r['High']):,}",
                    ]
                    for _, r in tdf.iterrows()
                ]
                story.append(
                    _styled_table(
                        ["Period", "Volume", "Pred. Fraud", "Fraud Rate", "Avg Amount", "Avg Risk", "Crit / High"],
                        t_rows,
                        [2.15 * inch, 0.9 * inch, 1.0 * inch, 1.0 * inch, 1.2 * inch, 1.0 * inch, landscape_w - 7.25 * inch],
                        st_map,
                    )
                )
                if type_col is not None and not typdf.empty:
                    story.append(
                        Paragraph(
                            escape_pdf_text(f"Transaction Type Breakdown ({type_col})"),
                            st_map["subsection"],
                        )
                    )
                    typ_rows = [
                        [
                            str(r["Transaction Type"]),
                            f"{int(r['Total Volume']):,}",
                            f"{int(r['Predicted Fraud']):,}",
                            f"{float(r['Fraud Rate (%)']):.2f}%",
                            f"{float(r['Avg Risk Score']):.2f}" if pd.notna(r["Avg Risk Score"]) else "N/A",
                        ]
                        for _, r in typdf.iterrows()
                    ]
                    story.append(
                        _styled_table(
                            ["Type", "Volume", "Predicted Fraud", "Fraud Rate (%)", "Avg Risk Score"],
                            typ_rows,
                            [2.2 * inch, 1.4 * inch, 1.6 * inch, 1.6 * inch, landscape_w - 6.8 * inch],
                            st_map,
                        )
                    )
                story.append(NextPageTemplate("Portrait"))
                story.append(PageBreak())

    # -------- 7. MODEL PERFORMANCE --------
    if "Model Performance" in valid_sections:
        story.append(_section_banner("Model Performance & Pipeline Specification", st_map, portrait_w))
        story.append(Spacer(1, 8))
        if not has_tx:
            story.append(
                Paragraph(
                    "Model Performance & Screening Specifications Unavailable: No fraud screening model was applied to "
                    "this dataset (Universal Data Quality inspection mode only). Fraud predictions and performance claims "
                    "are omitted cleanly.",
                    st_map["body"],
                )
            )
        else:
            info = model_info or {}
            spec_rows = [
                ["Model Class", str(info.get("model_type", "Verified Tree-Based Classifier")), "Complexity Units", str(info.get("n_estimators", "N/A"))],
                ["Input Features", str(info.get("n_features", "N/A")), "Active Threshold", f"{threshold:.2f}"],
            ]
            story.append(_styled_table(["Specification", "Value", "Specification", "Value"], spec_rows, [1.85 * inch, 1.78 * inch, 1.85 * inch, portrait_w - 5.48 * inch], st_map))
            story.append(Spacer(1, 8))

            if model_eval is None:
                story.append(
                    Paragraph(
                        "Live Model Performance Evaluation Metrics Unavailable: No binary ground-truth target column "
                        "(with both normal and fraud classes) was present in the analysed dataset, and FraudGuard does not "
                        "substitute reference benchmark numbers into live batch reports.",
                        st_map["body"],
                    )
                )
            else:
                eval_rows = [
                    ["Evaluation Target Column", str(model_eval["target_column"]), "Evaluated Samples", f"{model_eval['sample_count']:,}"],
                    ["Accuracy", f"{model_eval['accuracy_pct']:.2f}%", "Precision (Fraud)", f"{model_eval['precision_pct']:.2f}%"],
                    ["Recall (Fraud)", f"{model_eval['recall_pct']:.2f}%", "F1-Score (Fraud)", f"{model_eval['f1_pct']:.2f}%"],
                    ["ROC-AUC", f"{model_eval['roc_auc_pct']:.2f}%", "Confusion Matrix [TN, FP / FN, TP]", str(model_eval["confusion_matrix"])],
                ]
                story.append(_styled_table(["Evaluation Metric", "Measured Value", "Evaluation Metric", "Measured Value"], eval_rows, [2.0 * inch, 1.63 * inch, 2.0 * inch, portrait_w - 5.63 * inch], st_map))

    doc.build(
        story,
        canvasmaker=lambda *args, **kwargs: _NumberedCanvas(*args, generated_at=ts_str, **kwargs),
    )
    pdf_bytes = buf.getvalue()
    buf.close()
    return pdf_bytes
