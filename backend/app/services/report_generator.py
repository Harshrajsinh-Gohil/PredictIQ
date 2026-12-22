"""Report generation from stored results only (blueprint sections 6.11, 10).

PDF (ReportLab + server-side Matplotlib charts), Excel (OpenPyXL) and CSV.
Numbers are read directly from stored database records so that report values
match the application exactly. Exported text cells are protected against
formula injection.
"""
from __future__ import annotations

import csv
import io
import json
import logging
from datetime import datetime
from typing import Any
from xml.sax.saxutils import escape as xml_escape

from sqlalchemy.orm import Session

from ..config import REPORT_TEMPLATE_VERSION
from ..core.security import sha256_hex
from ..database import SessionLocal, utcnow
from ..models.orm import (
    Dataset,
    DatasetProfile,
    DatasetVersion,
    ModelCandidate,
    ModelEvaluation,
    ModelExplanation,
    Prediction,
    PredictionBatch,
    Report,
    TrainedModel,
    TrainingJob,
    User,
)
from . import narrative, visualization
from .audit import audit
from .ingestion import escape_spreadsheet_cell
from .prediction import sanitize_filename
from .storage import LocalStorage, get_storage

logger = logging.getLogger("predictiq.reports")

SPLIT_LABELS = {"cv": "Cross-validation", "validation": "Validation (model selection)", "test": "Test (held out, evaluated once)"}


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int):
        return f"{value:,}"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def _ts(dt: datetime | None) -> str:
    return dt.isoformat() + "Z" if dt else "n/a"


def _load_context(db: Session, user: User, model: TrainedModel, report: Report) -> dict[str, Any]:
    job = db.get(TrainingJob, model.job_id)
    result = (job.result_json if job else None) or {}
    version = db.get(DatasetVersion, job.dataset_version_id) if job else None
    dataset = db.get(Dataset, version.dataset_id) if version else None
    profile_row = db.query(DatasetProfile).filter(DatasetProfile.dataset_version_id == version.id).first() if version else None
    profile = (profile_row.profile_json if profile_row else {}) or {}
    explanation_row = (
        db.query(ModelExplanation)
        .filter(ModelExplanation.model_id == model.id, ModelExplanation.kind == "global")
        .order_by(ModelExplanation.created_at.desc())
        .first()
    )
    explanation = explanation_row.data_json if explanation_row else None
    candidates = {c.id: c for c in (job.candidates if job else [])}
    evaluations = (
        db.query(ModelEvaluation).filter(ModelEvaluation.candidate_id == model.candidate_id).all() if model.candidate_id else []
    )
    return {
        "job": job,
        "result": result,
        "version": version,
        "dataset": dataset,
        "profile": profile,
        "explanation": explanation,
        "candidates": candidates,
        "evaluations": evaluations,
    }


# --------------------------------------------------------------------------- #
# PDF
# --------------------------------------------------------------------------- #
def build_pdf(db: Session, user: User, model: TrainedModel, report: Report) -> bytes:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.lib.utils import ImageReader
    from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    ctx = _load_context(db, user, model, report)
    result = ctx["result"]
    narrative_data = narrative.generate_report_narrative(db, user, model.id, mode=report.narrative_mode)
    facts = narrative_data["facts"]
    version: DatasetVersion | None = ctx["version"]
    dataset: Dataset | None = ctx["dataset"]
    profile = ctx["profile"]
    explanation = ctx["explanation"]
    job: TrainingJob | None = ctx["job"]

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("PIQTitle", parent=styles["Title"], fontSize=20, leading=24, textColor=colors.HexColor("#0f3d5e"), spaceAfter=6)
    h1 = ParagraphStyle("PIQH1", parent=styles["Heading1"], fontSize=13, leading=16, textColor=colors.HexColor("#0f3d5e"), spaceBefore=10, spaceAfter=4)
    h2 = ParagraphStyle("PIQH2", parent=styles["Heading2"], fontSize=10.5, leading=13, textColor=colors.HexColor("#17496b"), spaceBefore=6, spaceAfter=3)
    body = ParagraphStyle("PIQBody", parent=styles["BodyText"], fontSize=9, leading=12.2, spaceAfter=4)
    small = ParagraphStyle("PIQSmall", parent=styles["BodyText"], fontSize=7.6, leading=10, textColor=colors.HexColor("#444444"))
    cell = ParagraphStyle("PIQCell", parent=styles["BodyText"], fontSize=7.8, leading=10)
    cell_header = ParagraphStyle("PIQCellH", parent=styles["BodyText"], fontSize=8, leading=10, textColor=colors.white)

    def P(text: Any, style=body) -> Paragraph:
        return Paragraph(xml_escape(str(text)).replace("\n", "<br/>"), style)

    def make_table(headers: list[str], rows: list[list[Any]], widths: list[float] | None = None) -> Table:
        data = [[P(h, cell_header) for h in headers]] + [[P(c, cell) for c in row] for row in rows]
        table = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
        table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17496b")),
                    ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#b8c4ce")),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f3f7fa")]),
                    ("LEFTPADDING", (0, 0), (-1, -1), 4),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                    ("TOPPADDING", (0, 0), (-1, -1), 3),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                ]
            )
        )
        return table

    def image_flowable(png: bytes | None, width: float = 168 * mm) -> Image | None:
        if not png:
            return None
        reader = ImageReader(io.BytesIO(png))
        iw, ih = reader.getSize()
        height = width * ih / iw if iw else 80 * mm
        return Image(io.BytesIO(png), width=width, height=height)

    story: list[Any] = []
    primary = facts["model"].get("primary_metric") or "primary metric"
    test = facts.get("test") or {}
    test_details = (result.get("test") or {}).get("details") or {}
    classes = ((model.input_schema_json or {}).get("target", {}) or {}).get("classes") or []
    baseline = model.baseline_comparison_json or {}
    calibration = model.calibration_json or {}
    interval = model.interval_method_json or {}

    # 1. Cover and metadata
    story.append(P("PredictIQ Prediction Report", title_style))
    story.append(P(f"{model.name}", h2))
    story.append(P(narrative.DISCLAIMER, small))
    story.append(Spacer(1, 4 * mm))
    meta_rows = [
        ["Report ID", report.id],
        ["Generated at (UTC)", _ts(report.created_at)],
        ["Template version", report.template_version],
        ["Narrative mode", f"{narrative_data['mode'].upper()}" + (" (AI-assisted)" if narrative_data["ai_assisted"] else " (deterministic template)")],
        ["Narrative note", narrative_data["note"]],
        ["Dataset", f"{dataset.name if dataset else 'n/a'} (version {version.version_no if version else 'n/a'})"],
        ["Dataset content SHA-256", version.content_sha256 if version else "n/a"],
        ["Model", f"{model.name} (version {model.version_no})"],
        ["Algorithm", facts["model"].get("selected_display_name") or model.algorithm],
        ["Task", f"{model.task_type} — target column '{model.target_column}'"],
        ["Primary metric", f"{narrative.metric_label(primary)} — {facts['model'].get('primary_reason') or ''}"],
        ["Reproducibility seed", str(facts["training"].get("seed"))],
    ]
    story.append(make_table(["Item", "Value"], meta_rows, [42 * mm, 122 * mm]))
    story.append(PageBreak())

    # 2. Executive summary
    story.append(P("1. Executive summary", h1))
    for paragraph in narrative_data["text"].split("\n\n"):
        story.append(P(paragraph))
    story.append(P(f"Summary mode: {narrative_data['mode']}. {narrative_data['note']}", small))

    # 3. Dataset overview and quality
    story.append(P("2. Dataset overview and data quality", h1))
    ds = facts["dataset"]
    overview_rows = [
        ["Name", ds.get("name") or "n/a"],
        ["Version", ds.get("version_no")],
        ["Rows", _fmt(ds.get("rows"), 0)],
        ["Columns", _fmt(ds.get("columns"), 0)],
        ["Duplicate rows", _fmt(ds.get("duplicate_rows"), 0)],
        ["Missing cells (%)", _fmt(ds.get("missing_pct"))],
        ["Quality score", f"{_fmt(ds.get('quality_score'), 1)} / 100 (grade {ds.get('quality_grade') or 'n/a'})"],
        ["Sensitive columns (excluded by default)", ", ".join(c["display_name"] for c in ds.get("sensitive_columns") or []) or "none detected"],
    ]
    story.append(make_table(["Field", "Value"], overview_rows, [52 * mm, 112 * mm]))
    story.append(Spacer(1, 2 * mm))
    quality_rows = [[i["check"], i["status"], i["detail"]] for i in (ds.get("quality_items") or [])]
    if quality_rows:
        story.append(P("Quality checks", h2))
        story.append(make_table(["Check", "Status", "Detail"], quality_rows, [36 * mm, 16 * mm, 112 * mm]))

    # 4. Preprocessing and assumptions
    story.append(P("3. Preprocessing, assumptions and split", h1))
    preprocessing_cfg = (model.pipeline_config_json or {}).get("preprocessing") or {}
    split = job.split_spec_json if job else {}
    prep_rows = [
        ["Split method", split.get("method", "n/a")],
        ["Training rows", _fmt(split.get("train_rows"), 0)],
        ["Validation rows", _fmt(split.get("validation_rows"), 0)],
        ["Test rows", _fmt(split.get("test_rows"), 0)],
        ["Total usable rows", _fmt(split.get("total_usable_rows"), 0)],
        ["Random seed", split.get("seed", "n/a")],
        ["Group column", split.get("group_column") or "none"],
        ["Features used", ", ".join(f.get("display_name", f["name"]) for f in (model.input_schema_json or {}).get("features", []))],
        ["Preprocessing config", json.dumps(preprocessing_cfg, ensure_ascii=False)],
        ["Best hyperparameters", json.dumps((model.pipeline_config_json or {}).get("best_params") or {}, ensure_ascii=False)],
    ]
    story.append(make_table(["Item", "Value"], prep_rows, [42 * mm, 122 * mm]))
    story.append(P("All preprocessing is fitted inside the saved pipeline on training data only and is applied identically at prediction time.", small))

    # 5. Training configuration
    story.append(P("4. Training configuration", h1))
    train_rows = [
        ["Preset", facts["training"].get("preset")],
        ["Training job ID", facts["training"].get("job_id")],
        ["Candidate algorithms tested (completed)", str(sum(1 for r in facts.get("comparison") or [] if r.get("status") == "succeeded"))],
        ["Candidate algorithms that failed", str(sum(1 for r in facts.get("comparison") or [] if r.get("status") == "failed"))],
        ["Duration (seconds)", _fmt(facts["training"].get("duration_seconds"), 2)],
        ["Primary metric", f"{narrative.metric_label(primary)} — {facts['model'].get('primary_reason') or ''}"],
        ["Test policy", "The test set was not used for model selection or tuning. It is evaluated once after selection."],
    ]
    story.append(make_table(["Item", "Value"], train_rows, [52 * mm, 112 * mm]))

    # 6. Algorithms tested and settings
    story.append(P("5. Algorithms tested and settings", h1))
    comp_rows = []
    for r in facts.get("comparison") or []:
        comp_rows.append(
            [
                r.get("display_name", r.get("algorithm")),
                "baseline" if r.get("is_baseline") else "candidate",
                r.get("status"),
                _fmt(r.get("cv_primary_mean")),
                _fmt(r.get("validation_primary")),
                _fmt(r.get("delta_vs_baseline")),
                _fmt(r.get("train_seconds"), 2),
                (r.get("params") or {}).get("__json__") if isinstance(r.get("params"), dict) and "__json__" in (r.get("params") or {}) else json.dumps(r.get("params") or {}, ensure_ascii=False),
            ]
        )
    if comp_rows:
        story.append(make_table(
            ["Algorithm", "Type", "Status", f"CV {narrative.metric_label(primary)}", "Validation", "Δ vs baseline", "Seconds", "Best parameters"],
            comp_rows,
            [30 * mm, 13 * mm, 14 * mm, 18 * mm, 16 * mm, 16 * mm, 13 * mm, 44 * mm],
        ))
    # 7. Model comparison chart
    chart = visualization.bar_chart(
        [r.get("display_name", r.get("algorithm", "")) for r in (facts.get("comparison") or []) if r.get("status") == "succeeded" and r.get("validation_primary") is not None],
        [r.get("validation_primary") for r in (facts.get("comparison") or []) if r.get("status") == "succeeded" and r.get("validation_primary") is not None],
        f"Validation {narrative.metric_label(primary)} by candidate",
        narrative.metric_label(primary),
    )
    flow = image_flowable(chart)
    if flow:
        story.append(P("6. Model comparison", h1))
        story.append(flow)

    # 8. Selected model and actual evaluation metrics
    story.append(P("7. Selected model and evaluation metrics", h1))
    story.append(P(
        f"Selected model: {facts['model'].get('selected_display_name') or model.algorithm}. "
        f"Baseline comparison: {baseline.get('baseline_display_name', 'baseline')} validation {narrative.metric_label(primary)} "
        f"{_fmt(baseline.get('baseline_validation'))} vs {_fmt(baseline.get('model_validation'))} "
        f"(improvement {_fmt(baseline.get('delta'))}, 95% CI {_fmt(baseline.get('ci_low'))} to {_fmt(baseline.get('ci_high'))}; "
        f"CV {_fmt(baseline.get('cv_mean'))} vs baseline {_fmt(baseline.get('baseline_cv_mean'))}). Reliable improvement: {_fmt(baseline.get('reliable'))}."
    ))
    eval_rows: list[list[Any]] = []
    for ev in ctx["evaluations"]:
        name = ev.metric_name
        higher = name not in narrative.LOWER_IS_BETTER
        eval_rows.append([SPLIT_LABELS.get(ev.split_name, ev.split_name), narrative.metric_label(name), float(ev.metric_value), ev.metric_ci_low, ev.metric_ci_high])
    # Include final test metrics that belong to the selected model (stored in result_json when not duplicated).
    stored = {(r[0], r[1]) for r in eval_rows}
    for name, value in (test.get("metrics") or {}).items():
        if value is not None and ("Test (held out, evaluated once)", narrative.metric_label(name)) not in stored:
            ci = test.get("primary_ci") or [None, None]
            eval_rows.append(["Test (held out, evaluated once)", narrative.metric_label(name), float(value), ci[0] if name == primary else None, ci[1] if name == primary else None])
    if eval_rows:
        story.append(make_table(["Split", "Metric", "Value", "CI low", "CI high"], [[r[0], r[1], _fmt(r[2], 6), _fmt(r[3], 6), _fmt(r[4], 6)] for r in eval_rows], [52 * mm, 44 * mm, 26 * mm, 21 * mm, 21 * mm]))
    story.append(P("Cross-validation intervals are mean ± 1.96 × standard error across folds. Validation and test intervals are 95% bootstrap intervals for the primary metric. Confidence intervals describe uncertainty of an estimated metric.", small))
    if calibration:
        story.append(P(f"Calibration: {calibration.get('status')} {('(' + str(calibration.get('method')) + ')') if calibration.get('method') else ''}. {calibration.get('note') or ''}", body))
    if interval:
        story.append(P(
            f"Prediction interval method: {interval.get('method')}; nominal coverage {_fmt((interval.get('nominal_coverage') or 0) * 100, 0) if interval.get('nominal_coverage') is not None else 'n/a'}%; "
            f"calibration size {interval.get('calibration_size', 'n/a')}; empirical coverage on test {_fmt((interval.get('test_empirical_coverage') or 0) * 100, 1) if interval.get('test_empirical_coverage') is not None else 'n/a'}%. "
            "A prediction interval is a range for an individual value, not an accuracy score.",
            body,
        ))

    # 9. Predictions
    story.append(P("8. Stored predictions", h1))
    recent = facts["predictions"].get("recent") or []
    story.append(P(f"Stored single predictions for this model: {facts['predictions'].get('count')}. Stored batch prediction jobs: {facts['predictions'].get('batches')}."))
    if report.include_predictions and recent:
        pred_rows = []
        for p in recent:
            value = p.get("prediction")
            if p.get("probabilities"):
                value = f"{value} (probabilities: " + ", ".join(f"{k}={_fmt(v)}" for k, v in p["probabilities"].items()) + ")"
            if p.get("prediction_interval"):
                value = f"{value} (interval {_fmt(p['prediction_interval'][0])} to {_fmt(p['prediction_interval'][1])})"
            pred_rows.append([p.get("prediction_id", "")[:8], (p.get("created_at") or "")[:19], value, "; ".join(w.get("message", "") for w in p.get("warnings") or []) or "-"])
        story.append(make_table(["Prediction", "Created (UTC)", "Result", "Warnings"], pred_rows, [20 * mm, 30 * mm, 64 * mm, 50 * mm]))
    elif not report.include_predictions:
        story.append(P("Prediction results were excluded from this report by request.", body))
    else:
        story.append(P("No stored single predictions exist for this model yet.", body))

    # 10. Charts
    story.append(P("9. Charts and visualizations", h1))
    added_any = False
    cm = test_details.get("confusion_matrix")
    if model.task_type == "classification" and cm:
        labels = [str(c) for c in classes] if classes else cm.get("labels", [])
        if len(labels) <= 12:
            png = visualization.confusion_matrix_chart(cm.get("matrix", []), labels, "Test confusion matrix")
            flow = image_flowable(png, width=118 * mm)
            if flow:
                story.append(P("Confusion matrix (test set)", h2))
                story.append(flow)
                added_any = True
    roc = test_details.get("roc")
    if roc and roc.get("curves"):
        png = visualization.line_chart(roc["curves"], "ROC curve (test set)", "False positive rate", "True positive rate", diagonal=True)
        flow = image_flowable(png, width=128 * mm)
        if flow:
            story.append(P("ROC curve (test set)", h2))
            story.append(flow)
            added_any = True
    calibration_curve = test_details.get("calibration")
    if calibration_curve and calibration_curve.get("bins"):
        png = visualization.calibration_chart(calibration_curve["bins"], "Calibration curve (test set)")
        flow = image_flowable(png, width=120 * mm)
        if flow:
            story.append(P("Calibration curve (test set)", h2))
            story.append(flow)
            added_any = True
    if model.task_type == "regression":
        avp = test_details.get("actual_vs_predicted")
        if avp:
            png = visualization.scatter_actual_predicted(avp.get("actual", []), avp.get("predicted", []), "Actual vs predicted (test set)")
            flow = image_flowable(png, width=122 * mm)
            if flow:
                story.append(P("Actual vs predicted (test set)", h2))
                story.append(flow)
                added_any = True
        res = test_details.get("residuals")
        if res:
            png = visualization.residual_plot(res.get("predicted", []), res.get("residual", []), "Residual plot (test set)")
            flow = image_flowable(png, width=122 * mm)
            if flow:
                story.append(P("Residuals (test set)", h2))
                story.append(flow)
                added_any = True
    exp_features = (explanation or {}).get("features") or []
    if exp_features:
        png = visualization.bar_chart(
            [f.get("display_name", f.get("feature")) for f in exp_features[:12]],
            [f.get("share_pct") for f in exp_features[:12]],
            "Feature importance (share of total attribution, %)",
            "Share (%)",
            horizontal=True,
        )
        flow = image_flowable(png, width=150 * mm)
        if flow:
            story.append(P("Global feature importance", h2))
            story.append(flow)
            added_any = True
    if not added_any:
        story.append(P("No chart data is available for this model.", body))

    # 11. Explainability
    story.append(P("10. Explainability", h1))
    if exp_features:
        story.append(P(f"Method: {(explanation or {}).get('method_label')} on a sample of {(explanation or {}).get('sample_size')} rows from the stored model."))
        story.append(make_table(
            ["Feature", "Importance", "Share (%)"],
            [[f.get("display_name", f.get("feature")), _fmt(f.get("importance"), 6), _fmt(f.get("share_pct"), 2)] for f in exp_features],
            [80 * mm, 42 * mm, 42 * mm],
        ))
        story.append(P((explanation or {}).get("caution") or narrative.DISCLAIMER, small))
    else:
        story.append(P("No stored explanation is available for this model.", body))

    # 12. Fairness (if computed)
    fairness = result.get("fairness") or {}
    if fairness.get("columns"):
        story.append(P("11. Fairness checks (test set)", h1))
        for col in fairness["columns"]:
            story.append(P(f"Sensitive column: {col.get('column')}", h2))
            rows = []
            for g in col.get("groups", []):
                if model.task_type == "classification":
                    rows.append([
                        g.get("group"), g.get("count"), _fmt(g.get("accuracy")), _fmt(g.get("selection_rate")), _fmt(g.get("recall")), _fmt(g.get("precision")), _fmt(g.get("false_positive_rate")),
                    ])
                else:
                    rows.append([g.get("group"), g.get("count"), _fmt(g.get("mae")), _fmt(g.get("rmse")), _fmt(g.get("mean_residual"))])
            if model.task_type == "classification":
                story.append(make_table(["Group", "N", "Accuracy", "Selection rate", "Recall", "Precision", "FPR"], rows, [30 * mm, 14 * mm, 20 * mm, 26 * mm, 20 * mm, 22 * mm, 20 * mm]))
            else:
                story.append(make_table(["Group", "N", "MAE", "RMSE", "Mean residual"], rows, [46 * mm, 18 * mm, 28 * mm, 28 * mm, 36 * mm]))
        story.append(P(fairness.get("note") or "", small))
        if fairness.get("high_stakes_caution"):
            story.append(P("High-stakes use detected. Human review is recommended before acting on predictions.", small))

    # 13. Limitations and uncertainty
    story.append(P("12. Limitations and uncertainty", h1))
    for limitation in facts.get("limitations") or []:
        story.append(P(f"• {limitation}"))
    for warning in facts.get("warnings") or []:
        story.append(P(f"• Warning: {warning}"))

    # 14. Appendix
    story.append(P("13. Appendix — reproducibility record", h1))
    repro = facts["training"].get("reproducibility") or {}
    repro_rows = [
        ["Dataset version ID", repro.get("dataset_version_id")],
        ["Dataset content SHA-256", repro.get("dataset_sha256")],
        ["Seed", repro.get("seed")],
        ["Preset", repro.get("preset")],
        ["Split", json.dumps(repro.get("split") or {}, ensure_ascii=False)],
        ["Transform log", json.dumps(repro.get("transform_log") or [], ensure_ascii=False)],
        ["Library versions", json.dumps(repro.get("library_versions") or {}, ensure_ascii=False)],
        ["Model artifact SHA-256", model.artifact_sha256],
        ["Report content SHA-256", "computed after generation and stored with the report record"],
        ["Application version", repro.get("app_version", "1.0.0")],
    ]
    story.append(make_table(["Item", "Value"], repro_rows, [44 * mm, 120 * mm]))
    story.append(Spacer(1, 3 * mm))
    story.append(P(narrative.DISCLAIMER, small))

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, leftMargin=20 * mm, rightMargin=20 * mm, topMargin=18 * mm, bottomMargin=18 * mm, title=f"PredictIQ Report — {model.name}", author="PredictIQ")

    def footer(canvas, doc_):
        canvas.saveState()
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(colors.HexColor("#666666"))
        canvas.drawString(20 * mm, 10 * mm, f"PredictIQ report {report.id} · Model {model.id} · Template v{REPORT_TEMPLATE_VERSION}")
        canvas.drawRightString(190 * mm, 10 * mm, f"Page {doc_.page}")
        canvas.restoreState()

    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return buffer.getvalue()


# --------------------------------------------------------------------------- #
# Excel
# --------------------------------------------------------------------------- #
def _safe_cell(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, (dict, list)):
        value = json.dumps(value, ensure_ascii=False, default=str)
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        try:
            if value != value:  # NaN
                return ""
        except Exception:
            pass
        return value
    text = str(value)
    return escape_spreadsheet_cell(text)


def _write_sheet(ws, headers: list[str], rows: list[list[Any]], widths: list[int] | None = None) -> None:
    from openpyxl.styles import Font, PatternFill

    ws.append(headers)
    header_fill = PatternFill("solid", fgColor="17496B")
    for cell in ws[1]:
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = header_fill
    for row in rows:
        ws.append([_safe_cell(v) for v in row])
    ws.freeze_panes = "A2"
    for i, header in enumerate(headers):
        width = widths[i] if widths and i < len(widths) else max(12, min(48, len(str(header)) + 4))
        ws.column_dimensions[ws.cell(row=1, column=i + 1).column_letter].width = width


def build_xlsx(db: Session, user: User, model: TrainedModel, report: Report) -> bytes:
    from openpyxl import Workbook

    ctx = _load_context(db, user, model, report)
    result = ctx["result"]
    version: DatasetVersion | None = ctx["version"]
    explanation = ctx["explanation"]
    facts = narrative.build_model_facts(db, user, model.id)
    wb = Workbook()

    # Sheet 1: Model Metrics (stored evaluation rows)
    ws = wb.active
    ws.title = "Model Metrics"
    rows = []
    for ev in ctx["evaluations"]:
        rows.append([SPLIT_LABELS.get(ev.split_name, ev.split_name), ev.metric_name, float(ev.metric_value), ev.metric_ci_low, ev.metric_ci_high])
    _write_sheet(ws, ["Split", "Metric", "Value", "CI low", "CI high"], rows, [30, 24, 16, 16, 16])
    ws.append([])
    ws.append(["Primary metric", facts["model"].get("primary_metric")])
    ws.append(["Primary metric reason", facts["model"].get("primary_reason")])
    base = model.baseline_comparison_json or {}
    ws.append(["Baseline algorithm", base.get("baseline_display_name") or base.get("baseline_algorithm")])
    ws.append(["Baseline validation", base.get("baseline_validation")])
    ws.append(["Model validation", base.get("model_validation")])
    ws.append(["Improvement (delta)", base.get("delta")])
    ws.append(["Improvement 95% CI low", base.get("ci_low")])
    ws.append(["Improvement 95% CI high", base.get("ci_high")])
    ws.append(["Required margin", base.get("margin")])
    ws.append(["Reliable improvement", "yes" if base.get("reliable") else "no"])
    ws.append(["Calibration status", (model.calibration_json or {}).get("status")])
    ws.append(["Calibration method", (model.calibration_json or {}).get("method")])
    ws.append(["Interval method", (model.interval_method_json or {}).get("method")])
    ws.append(["Interval nominal coverage", (model.interval_method_json or {}).get("nominal_coverage")])
    ws.append(["Interval empirical coverage (test)", (model.interval_method_json or {}).get("test_empirical_coverage")])

    # Sheet 2: Model Comparison
    ws2 = wb.create_sheet("Model Comparison")
    comp_rows = []
    for r in facts.get("comparison") or []:
        comp_rows.append(
            [
                r.get("display_name"),
                r.get("algorithm"),
                "baseline" if r.get("is_baseline") else "candidate",
                r.get("status"),
                "yes" if r.get("is_selected") else "no",
                r.get("cv_primary_mean"),
                r.get("cv_primary_std"),
                r.get("validation_primary"),
                r.get("delta_vs_baseline"),
                r.get("train_seconds"),
                r.get("tuning_trials"),
                json.dumps(r.get("params") or {}, ensure_ascii=False),
                r.get("failure_reason") or "",
            ]
        )
    _write_sheet(
        ws2,
        ["Algorithm", "Key", "Type", "Status", "Selected", "CV primary", "CV std", "Validation primary", "Delta vs baseline", "Train seconds", "Trials", "Best parameters", "Failure reason"],
        comp_rows,
        [34, 24, 12, 12, 10, 13, 11, 17, 17, 13, 9, 46, 34],
    )

    # Sheet 3: Predictions
    ws3 = wb.create_sheet("Predictions")
    preds = (
        db.query(Prediction)
        .filter(Prediction.user_id == user.id, Prediction.model_id == model.id)
        .order_by(Prediction.created_at.asc())
        .limit(5000)
        .all()
    )
    pred_rows = []
    for p in preds:
        out = p.output_json or {}
        pred_rows.append(
            [
                p.id,
                _ts(p.created_at),
                model.id,
                model.version_no,
                model.task_type,
                out.get("prediction"),
                out.get("model_estimated_probability"),
                (out.get("prediction_interval") or [None, None])[0] if out.get("prediction_interval") else None,
                (out.get("prediction_interval") or [None, None])[1] if out.get("prediction_interval") else None,
                "; ".join(p.warnings_json or []),
                json.dumps(p.input_json or {}, ensure_ascii=False, default=str),
            ]
        )
    _write_sheet(
        ws3,
        ["Prediction ID", "Created (UTC)", "Model ID", "Model version", "Task type", "Prediction", "Estimated probability", "Interval low", "Interval high", "Warnings", "Input (JSON)"],
        pred_rows,
        [38, 22, 38, 13, 14, 18, 20, 13, 13, 36, 50],
    )
    if len(pred_rows) >= 5000:
        ws3.append(["Note: only the first 5000 single predictions are included in this sheet."])
    ws3b = wb.create_sheet("Prediction Batches")
    batches = db.query(PredictionBatch).filter(PredictionBatch.user_id == user.id, PredictionBatch.model_id == model.id).order_by(PredictionBatch.created_at.asc()).all()
    _write_sheet(
        ws3b,
        ["Batch ID", "Status", "File", "Rows", "Rows predicted", "Rows with errors", "Drift flagged", "Created (UTC)", "Summary JSON"],
        [[b.id, b.status, b.original_filename, b.row_count, b.processed_rows, (b.summary_json or {}).get("rows_with_errors"), "yes" if (b.drift_json or {}).get("overall_flag") else "no", _ts(b.created_at), json.dumps(b.summary_json or {}, ensure_ascii=False)] for b in batches],
        [38, 12, 24, 10, 14, 15, 13, 22, 50],
    )

    # Sheet 4: Dataset Schema
    ws4 = wb.create_sheet("Dataset Schema")
    schema_rows = []
    if version:
        for col in (version.schema_json or {}).get("columns", []):
            schema_rows.append(
                [
                    col.get("name"),
                    col.get("display_name"),
                    col.get("dtype"),
                    "yes" if col.get("nullable") else "no",
                    col.get("missing_count"),
                    col.get("missing_pct"),
                    col.get("distinct_count"),
                    "yes" if col.get("sensitive") else "no",
                    "; ".join(col.get("sensitive_reasons") or []),
                ]
            )
    _write_sheet(
        ws4,
        ["Column", "Display name", "Inferred type", "Nullable", "Missing count", "Missing %", "Distinct count", "Potentially sensitive", "Sensitive reasons"],
        schema_rows,
        [24, 26, 16, 10, 14, 11, 14, 20, 40],
    )

    # Sheet 5: Transform Log
    ws5 = wb.create_sheet("Transform Log")
    transform_rows = []
    if version:
        transform_rows.append(["version", version.version_no, "", "", "", "", "Dataset version created"])
        for entry in version.transform_log_json or []:
            transform_rows.append(
                [
                    "cleaning_action",
                    entry.get("action"),
                    json.dumps(entry.get("params") or {}, ensure_ascii=False),
                    entry.get("by") or "",
                    entry.get("at") or "",
                    entry.get("note") or "",
                ]
            )
    pipeline_cfg = (model.pipeline_config_json or {}).get("preprocessing") or {}
    for key, value in pipeline_cfg.items():
        transform_rows.append(["preprocessing_config", key, json.dumps(value, ensure_ascii=False), "model pipeline", "", "Applied inside the fitted pipeline on training data only"])
    _write_sheet(ws5, ["Kind", "Action / key", "Parameters / value", "By", "At (UTC)", "Note"], transform_rows, [22, 28, 52, 18, 22, 44])

    # Sheet 6: Feature Importance
    ws6 = wb.create_sheet("Feature Importance")
    exp = explanation or {}
    _write_sheet(
        ws6,
        ["Feature", "Display name", "Importance", "Share (%)"],
        [[f.get("feature"), f.get("display_name"), f.get("importance"), f.get("share_pct")] for f in exp.get("features") or []],
        [28, 28, 16, 12],
    )
    ws6.append([])
    ws6.append(["Method", exp.get("method_label") or "n/a"])
    ws6.append(["Sample size", exp.get("sample_size") or "n/a"])
    ws6.append(["Caution", exp.get("caution") or ""])

    ws7 = wb.create_sheet("Fairness")
    fairness = result.get("fairness") or {}
    fair_rows = []
    for col in fairness.get("columns") or []:
        for g in col.get("groups") or []:
            if model.task_type == "classification":
                fair_rows.append([col.get("column"), g.get("group"), g.get("count"), g.get("accuracy"), g.get("selection_rate"), g.get("recall"), g.get("precision"), g.get("false_positive_rate")])
            else:
                fair_rows.append([col.get("column"), g.get("group"), g.get("count"), g.get("mae"), g.get("rmse"), g.get("mean_residual")])
    if model.task_type == "classification":
        _write_sheet(ws7, ["Sensitive column", "Group", "Count", "Accuracy", "Selection rate", "Recall", "Precision", "False positive rate"], fair_rows, [22, 24, 10, 12, 16, 12, 12, 20])
    else:
        _write_sheet(ws7, ["Sensitive column", "Group", "Count", "MAE", "RMSE", "Mean residual"], fair_rows, [22, 24, 10, 12, 12, 16])
    ws7.append([])
    ws7.append(["Note", fairness.get("note") or "No fairness columns were selected for this model."])

    buffer = io.BytesIO()
    wb.save(buffer)
    return buffer.getvalue()


# --------------------------------------------------------------------------- #
# CSV
# --------------------------------------------------------------------------- #
def build_csv(db: Session, user: User, model: TrainedModel, report: Report) -> bytes:
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    header = ["prediction_id", "model_id", "model_version", "model_name", "task_type", "created_at", "prediction", "model_estimated_probability", "interval_low", "interval_high", "warnings", "input_json"]
    writer.writerow(header)
    preds = (
        db.query(Prediction)
        .filter(Prediction.user_id == user.id, Prediction.model_id == model.id)
        .order_by(Prediction.created_at.asc())
        .all()
    )
    for p in preds:
        out = p.output_json or {}
        interval = out.get("prediction_interval") or [None, None]
        row = [
            p.id,
            model.id,
            model.version_no,
            model.name,
            model.task_type,
            _ts(p.created_at),
            out.get("prediction"),
            out.get("model_estimated_probability"),
            interval[0] if out.get("prediction_interval") else None,
            interval[1] if out.get("prediction_interval") else None,
            "; ".join(p.warnings_json or []),
            json.dumps(p.input_json or {}, ensure_ascii=False, default=str),
        ]
        writer.writerow([escape_spreadsheet_cell(v) if isinstance(v, str) else v for v in row])
    return buffer.getvalue().encode("utf-8")


def run_report_job(report_id: str) -> None:
    db = SessionLocal()
    storage = get_storage()
    report = db.get(Report, report_id)
    if report is None:
        db.close()
        return
    try:
        if report.status in ("succeeded", "failed"):
            return
        report.status = "running"
        db.commit()
        user = db.get(User, report.user_id)
        model = db.get(TrainedModel, report.model_id)
        if user is None or model is None or model.deleted_at is not None or model.user_id != report.user_id:
            raise RuntimeError("The model or owner for this report no longer exists.")
        if report.format == "pdf":
            data = build_pdf(db, user, model, report)
            ext = "pdf"
        elif report.format == "xlsx":
            data = build_xlsx(db, user, model, report)
            ext = "xlsx"
        elif report.format == "csv":
            data = build_csv(db, user, model, report)
            ext = "csv"
        else:
            raise RuntimeError(f"Unsupported report format: {report.format}")
        key = storage.new_key(f"reports/{user.id}", f".{ext}")
        storage.save_bytes(key, data)
        report.storage_key = key
        report.sha256 = sha256_hex(data)
        report.size_bytes = len(data)
        report.filename = sanitize_filename(f"predictiq_{model.target_column}_v{model.version_no}_{report.id[:8]}.{ext}", f"predictiq_report.{ext}")
        report.status = "succeeded"
        report.completed_at = utcnow()
        audit(
            db,
            "report.generated",
            actor_user_id=user.id,
            resource_type="report",
            resource_id=report.id,
            metadata={"format": report.format, "model_id": model.id, "size_bytes": len(data), "sha256": report.sha256},
        )
        db.commit()
    except Exception as exc:
        logger.exception("Report generation failed for %s", report_id)
        db.rollback()
        fresh = db.get(Report, report_id)
        if fresh is not None:
            fresh.status = "failed"
            fresh.error_message = f"Report generation failed: {str(exc)[:300]}"
            fresh.completed_at = utcnow()
            db.commit()
    finally:
        db.close()


def report_to_dict(report: Report) -> dict[str, Any]:
    return {
        "id": report.id,
        "model_id": report.model_id,
        "job_id": report.job_id,
        "format": report.format,
        "template_version": report.template_version,
        "status": report.status,
        "filename": report.filename,
        "sha256": report.sha256,
        "size_bytes": report.size_bytes,
        "error_message": report.error_message,
        "narrative_mode": report.narrative_mode,
        "include_predictions": report.include_predictions,
        "created_at": _ts(report.created_at),
        "completed_at": _ts(report.completed_at),
        "download_available": bool(report.storage_key and report.status == "succeeded"),
    }
