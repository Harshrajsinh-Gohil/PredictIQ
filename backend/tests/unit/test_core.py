"""Unit tests for ingestion, profiling, task detection, leakage, sufficiency,
cleaning, metrics, preprocessing, quotas and the narrative number guard."""
from __future__ import annotations

import io
import math

import numpy as np
import pandas as pd
import pytest

from app.core.errors import AppError
from app.services import evaluation, leakage, narrative, task_detection
from app.services.cleaning import apply_cleaning
from app.services.ingestion import parse_upload, read_csv_strings, typed_dataframe
from app.services.preprocessing import build_preprocessing, map_transformed_to_original
from app.services.profiling import infer_schema, profile_dataframe
from app.services.registry import get_library_versions
from app.services.sufficiency import check_sufficiency


def _prepare(csv_text: str):
    parsed = parse_upload(csv_text.encode("utf-8"), "test.csv")
    schema = infer_schema(parsed.df, parsed.display_names)
    profile, quality = profile_dataframe(parsed.df, schema, file_size_bytes=len(csv_text), content_sha256="x" * 64)
    typed = typed_dataframe(parsed.df, schema)
    return parsed, schema, profile, quality, typed


# --------------------------------------------------------------------------- #
# Ingestion
# --------------------------------------------------------------------------- #
def test_parse_csv_missing_tokens_and_headers():
    csv_text = " id , Name ,Name,10\n1,Alice,x,5\n2,,y,\n3,Bob,z,7\n"
    parsed = parse_upload(csv_text.encode("utf-8"), "t.csv")
    assert list(parsed.df.columns) == ["id", "Name", "Name_2", "c_10"]
    assert parsed.display_names["Name"] == "Name"
    assert parsed.display_names["Name_2"] == "Name"
    assert parsed.df.iloc[1, 1] == ""  # missing token normalized
    assert parsed.delimiter == ","


def test_unsupported_and_corrupt_files_rejected():
    with pytest.raises(AppError) as exc:
        parse_upload(b"abc", "data.xlsm")
    assert exc.value.code == "UNSUPPORTED_FILE"
    with pytest.raises(AppError) as exc:
        parse_upload(b"abc", "data.exe")
    assert exc.value.code == "UNSUPPORTED_FILE"
    with pytest.raises(AppError) as exc:
        parse_upload(b"PK\x03\x04not a real workbook", "data.xlsx")
    assert exc.value.code in ("PARSE_FAILED", "UNSUPPORTED_FILE")
    with pytest.raises(AppError) as exc:
        parse_upload(b"", "empty.csv")
    assert exc.value.code == "PARSE_FAILED"


def test_csv_formula_injection_flagged_and_escaped():
    csv_text = "name,value\n=CMD|' /C calc'!A0,5\n+sum(A1),6\nnormal,7\n"
    parsed = parse_upload(csv_text.encode("utf-8"), "t.csv")
    assert parsed.formula_flags["count"] == 2
    schema = infer_schema(parsed.df, parsed.display_names)
    assert schema["columns"][0]["dtype"] == "categorical"


def test_ragged_rows_are_padded():
    parsed = parse_upload(b"a,b,c\n1,2\n3,4,5,6\n", "t.csv")
    assert parsed.df.shape == (2, 4)
    assert any("different number of cells" in w for w in parsed.warnings) or any("more cells" in w for w in parsed.warnings)


def test_xlsx_roundtrip_and_zip_bomb_rejection():
    from openpyxl import Workbook

    wb = Workbook()
    ws = wb.active
    ws.title = "First"
    ws.append(["age", "city", "target"])
    ws.append([25, "Paris", 1])
    ws.append([40, "Rome", 0])
    ws2 = wb.create_sheet("Second")
    ws2.append(["x"])
    ws2.append([1])
    buf = io.BytesIO()
    wb.save(buf)
    parsed = parse_upload(buf.getvalue(), "book.xlsx", sheet_name="First")
    assert parsed.sheet_name == "First"
    assert list(parsed.df.columns) == ["age", "city", "target"]
    assert parsed.df.shape == (2, 3)
    assert any("sheets" in w for w in parsed.warnings)

    # Zip bomb: an XLSX archive whose uncompressed payload and ratio exceed the limits.
    import zipfile

    bomb = io.BytesIO()
    with zipfile.ZipFile(bomb, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", "<Types/>")
        zf.writestr("xl/worksheets/sheet1.xml", "<x>" + "<row/>" * 1_600_000 + "</x>")
    with pytest.raises(AppError) as exc:
        parse_upload(bomb.getvalue(), "bomb.xlsx")
    assert exc.value.code == "UNSUPPORTED_FILE"
    assert "zip bomb" in exc.value.message.lower() or "size limit" in exc.value.message.lower()


# --------------------------------------------------------------------------- #
# Profiling and type inference
# --------------------------------------------------------------------------- #
def test_schema_types_and_sensitive_detection():
    n = 60
    csv_text = "row_id,age,income,churn,email,signup_date,constant,note\n"
    for i in range(n):
        csv_text += f"{i},{20 + i % 40},{30000 + i * 100.5},{'yes' if i % 2 else 'no'},user{i}@example.com,2024-01-{(i % 28) + 1:02d},same,text value {i}\n"
    parsed, schema, profile, quality, typed = _prepare(csv_text)
    cols = {c["name"]: c for c in schema["columns"]}
    assert cols["row_id"]["dtype"] == "identifier"
    assert cols["age"]["dtype"] == "integer"
    assert cols["income"]["dtype"] == "number"
    assert cols["churn"]["dtype"] == "boolean"
    assert cols["email"]["dtype"] in ("categorical", "identifier", "text")
    assert cols["email"]["sensitive"] is True
    assert cols["signup_date"]["dtype"] == "datetime"
    assert cols["constant"]["dtype"] == "constant"
    assert 0 <= quality["score"] <= 100
    assert quality["items"]
    assert any(item["check"] == "Potentially sensitive columns" for item in quality["items"])


def test_profile_detects_missing_duplicates_outliers_and_imbalance():
    rows = ["age,income,churn"]
    for i in range(40):
        churn = "yes" if i < 37 else "no"  # 7.5% minority class
        rows.append(f"{20 + (i * 7) % 40},100{i % 3},{churn}")  # non-sequential ages
    rows.append(rows[1])  # duplicate
    rows.append("999,,")  # outlier + missing income and churn
    csv_text = "\n".join(rows) + "\n"
    parsed, schema, profile, quality, typed = _prepare(csv_text)
    assert profile["overview"]["duplicate_rows"] >= 1
    age_col = next(c for c in profile["columns"] if c["name"] == "age")
    assert age_col["outliers_iqr_count"] >= 1
    assert profile["overview"]["missing_cells"] > 0
    assert profile["class_balance"]["churn"]["imbalanced"] is True
    assert "correlations" in profile and profile["correlations"]["method"] == "pearson"


def test_datetime_ambiguity_detection():
    csv_text = "when,value\n01/02/2024,1\n03/04/2024,2\n05/06/2024,3\n07/08/2024,4\n"
    _, schema, _, _, _ = _prepare(csv_text)
    col = schema["columns"][0]
    assert col["dtype"] == "datetime"
    assert col["datetime_ambiguous"] is True


# --------------------------------------------------------------------------- #
# Task suggestions
# --------------------------------------------------------------------------- #
def test_task_suggestions_classification_regression_forecasting():
    csv_text = "date,amount,category,label\n"
    for i in range(30):
        csv_text += f"2024-01-{(i % 28) + 1:02d},{100 + i * 3.5},cat{i % 3},pos\n" if False else f"2024-01-{(i % 28) + 1:02d},{100 + i * 3.5},cat{i % 3},{'A' if i % 2 else 'B'}\n"
    parsed, schema, profile, _, _ = _prepare(csv_text)
    result = task_detection.suggest_tasks(schema, profile)
    tasks = {(s["task_type"], s["target_column"]) for s in result["suggestions"]}
    assert ("classification", "label") in tasks
    assert ("classification", "category") in tasks
    assert any(s["task_type"] == "regression" and s["target_column"] == "amount" for s in result["suggestions"])
    assert result["forecast_hint"]["supported"] is False
    assert result["forecast_hint"]["task_type"] == "forecasting"
    # The final column is never assumed automatically: every suggestion carries reasons.
    assert all(s["reasons"] for s in result["suggestions"])


def test_feature_selection_excludes_sensitive_identifiers():
    csv_text = "id,name,age,target\n1,Alice,30,1\n2,Bob,41,0\n3,Cara,29,1\n4,Dan,52,0\n"
    parsed, schema, _, _, _ = _prepare(csv_text)
    fsel = task_detection.feature_selection(schema, "target")
    names = [f["name"] for f in fsel["features"]]
    assert "age" in names
    assert "id" not in names
    assert "name" not in names
    excluded = {e["name"]: e["reason"] for e in fsel["excluded"]}
    assert "Identifier" in excluded["id"] or "identifier" in excluded["id"]
    assert "sensitive" in excluded["name"].lower()


# --------------------------------------------------------------------------- #
# Leakage and sufficiency
# --------------------------------------------------------------------------- #
def test_leakage_detects_planted_leak_feature():
    rng = np.random.default_rng(0)
    rows = ["age,noise,leak,target"]
    for i in range(80):
        target = i % 2
        rows.append(f"{20 + i % 30},{rng.integers(0, 100)},{'yes' if target else 'no'},{target}")
    parsed, schema, profile, _, typed = _prepare("\n".join(rows) + "\n")
    result = leakage.run_leakage_check(typed, schema, profile, "target", "classification", ["age", "noise", "leak"])
    types = {w["type"] for w in result["warnings"]}
    assert "single_feature_leak" in types
    leak_warning = next(w for w in result["warnings"] if w["type"] == "single_feature_leak")
    assert leak_warning["column"] == "leak"
    assert leak_warning["requires_acknowledgement"] is True


def test_leakage_detects_identifier_and_post_outcome_name():
    rows = ["refund_issued,row_id,x,target"]
    for i in range(60):
        rows.append(f"{(i * 7) % 3},{i},{i % 5},{i % 2}")
    parsed, schema, profile, _, typed = _prepare("\n".join(rows) + "\n")
    result = leakage.run_leakage_check(typed, schema, profile, "target", "classification", ["refund_issued", "row_id", "x"])
    cols = {(w["type"], w["column"]) for w in result["warnings"]}
    assert ("post_outcome_name", "refund_issued") in cols
    assert ("identifier_feature", "row_id") in cols


def test_sufficiency_refuses_tiny_or_single_class_data():
    rows = ["x1,x2,target"]
    for i in range(30):
        rows.append(f"{i},{i * 2},1")
    _, schema, profile, _, typed = _prepare("\n".join(rows) + "\n")
    result = check_sufficiency(typed, schema, "target", "classification", ["x1", "x2"])
    assert result["ok"] is False
    codes = {r["code"] for r in result["refusals"]}
    assert "TOO_FEW_ROWS" in codes
    assert "TARGET_SINGLE_CLASS" in codes


def test_sufficiency_refuses_rare_class_without_acknowledgement():
    rows = ["x,target"]
    for i in range(1200):
        rows.append(f"{i},{1 if i < 1190 else 0}")  # 10 rows in the minority class (0.83%)
    _, schema, _, _, typed = _prepare("\n".join(rows) + "\n")
    refused = check_sufficiency(typed, schema, "target", "classification", ["x"])
    assert refused["ok"] is False
    assert any(r["code"] == "SEVERE_IMBALANCE" for r in refused["refusals"])
    acked = check_sufficiency(typed, schema, "target", "classification", ["x"], acknowledge_imbalance=True)
    assert acked["ok"] is True
    assert any(w["code"] == "CLASS_IMBALANCE" for w in acked["warnings"])


def test_sufficiency_refuses_hashed_feature_or_no_features():
    rows = ["x,target"]
    for i in range(60):
        rows.append(f"{i % 2},{i % 2}")
    _, schema, _, _, typed = _prepare("\n".join(rows) + "\n")
    result = check_sufficiency(typed, schema, "target", "classification", [])
    assert result["ok"] is False
    assert any(r["code"] == "NO_USABLE_FEATURES" for r in result["refusals"])


# --------------------------------------------------------------------------- #
# Cleaning
# --------------------------------------------------------------------------- #
def test_cleaning_actions_never_modify_original_and_log():
    csv_text = "name,age,city\n Alice ,20 ,Paris\nBob,,\nAlice,20,Paris\nCara,999,\n"
    parsed, schema, _, _, _ = _prepare(csv_text)
    original = parsed.df.copy()
    cleaned, display, log, warnings = apply_cleaning(
        parsed.df,
        schema,
        [
            {"action": "trim_whitespace"},
            {"action": "drop_duplicates"},
            {"action": "impute_missing", "column": "age", "strategy": "median"},
            {"action": "cap_outliers", "column": "age", "lower_quantile": 0.0, "upper_quantile": 0.9},
            {"action": "standardize_categories", "column": "city", "mapping": {"Paris": "PARIS"}},
            {"action": "rename_column", "column": "city", "new_name": "City Name"},
            {"action": "change_type", "column": "age", "to": "number"},
        ],
        actor_id="tester",
    )
    assert len(cleaned) == 3
    assert "City_Name" in cleaned.columns
    assert cleaned["City_Name"].iloc[0] == "PARIS"
    assert (cleaned["age"] != "").all()
    assert len(log) == 7
    assert all(entry["by"] == "tester" and entry["at"] for entry in log)
    # Original untouched
    assert parsed.df.equals(original)


def test_cleaning_rejects_unknown_action_and_dropping_all_columns():
    parsed, schema, _, _, _ = _prepare("a,b\n1,2\n3,4\n")
    with pytest.raises(AppError):
        apply_cleaning(parsed.df, schema, [{"action": "rm -rf"}], actor_id="t")
    with pytest.raises(AppError):
        apply_cleaning(parsed.df, schema, [{"action": "drop_columns", "columns": ["a", "b"]}], actor_id="t")


def test_parse_date_and_type_conversion():
    parsed, schema, _, _, _ = _prepare("d,amount\n31/01/2024,10\n28/02/2024,20.5\nbad,30\n")
    cleaned, _, log, warnings = apply_cleaning(
        parsed.df, schema, [{"action": "parse_date", "column": "d", "dayfirst": True}], actor_id="t"
    )
    assert cleaned["d"].iloc[0] == "2024-01-31"
    assert cleaned["d"].iloc[2] == ""
    assert warnings
    cleaned2, _, _, _ = apply_cleaning(parsed.df, schema, [{"action": "change_type", "column": "amount", "to": "number"}], actor_id="t")
    assert cleaned2["amount"].iloc[1] == "20.5"


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def test_classification_metrics_match_sklearn_reference():
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

    y_true = np.array([0, 0, 1, 1, 1, 0, 1, 0, 1, 1])
    y_pred = np.array([0, 1, 1, 1, 0, 0, 1, 0, 1, 0])
    proba = np.column_stack([1 - (y_pred * 0.8 + 0.1), y_pred * 0.8 + 0.1])
    metrics, extra = evaluation.classification_metrics(y_true, y_pred, proba, 2, [0, 1])
    assert metrics["accuracy"] == round(float(accuracy_score(y_true, y_pred)), 6)
    assert metrics["f1_macro"] == round(float(f1_score(y_true, y_pred, average="macro")), 6)
    assert metrics["precision_macro"] == round(float(precision_score(y_true, y_pred, average="macro")), 6)
    assert metrics["recall_weighted"] == round(float(recall_score(y_true, y_pred, average="weighted")), 6)
    assert metrics["roc_auc"] is not None and 0.0 <= metrics["roc_auc"] <= 1.0
    cm = extra["confusion_matrix"]["matrix"]
    assert cm[0][0] + cm[0][1] + cm[1][0] + cm[1][1] == len(y_true)
    assert extra["roc"]["curves"] and extra["calibration"]["bins"]
    assert len(extra["per_class"]) == 2


def test_regression_metrics_match_reference():
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    y_true = np.array([1.0, 2.0, 3.5, 4.0, 5.5, 7.0])
    y_pred = np.array([1.1, 1.9, 3.7, 4.4, 5.0, 7.2])
    metrics, extra = evaluation.regression_metrics(y_true, y_pred)
    assert metrics["mae"] == round(float(mean_absolute_error(y_true, y_pred)), 6)
    assert metrics["rmse"] == round(math.sqrt(mean_squared_error(y_true, y_pred)), 6)
    assert metrics["r2"] == round(float(r2_score(y_true, y_pred)), 6)
    assert metrics["mape"] is not None
    assert extra["actual_vs_predicted"]["total"] == len(y_true)
    assert extra["error_by_range"]
    # MAPE suppressed when target contains zero
    metrics2, _ = evaluation.regression_metrics(np.array([0.0, 1.0, 2.0]), np.array([0.1, 1.0, 1.9]))
    assert metrics2["mape"] is None


def test_primary_metric_selection_imbalanced_vs_balanced():
    y_bal = np.array([0, 1] * 50)
    metric, reason = evaluation.primary_metric_for("classification", y_bal, 2)
    assert metric == "accuracy" and "balanced" in reason
    y_imb = np.array([0] * 95 + [1] * 5)
    metric2, reason2 = evaluation.primary_metric_for("classification", y_imb, 2)
    assert metric2 == "f1_macro" and "imbalanced" in reason2.lower()
    metric3, _ = evaluation.primary_metric_for("regression", np.arange(10.0), 0)
    assert metric3 == "r2"


def test_cross_validation_and_bootstrap_helpers():
    from sklearn.model_selection import StratifiedKFold

    rng = np.random.default_rng(1)
    X = pd.DataFrame({"a": rng.normal(size=80), "b": rng.normal(size=80)})
    y = (X["a"] + rng.normal(scale=0.5, size=80) > 0).astype(int)
    schema = {"columns": [{"name": "a", "dtype": "number"}, {"name": "b", "dtype": "number"}]}
    pipe = build_preprocessing(schema, ["a", "b"], task_type="classification", model_kind="linear", config=None, n_classes=2)
    Z = pipe.fit_transform(X, y)
    assert Z.shape[1] == 2
    names = list(pipe.get_feature_names_out())
    assert map_transformed_to_original(names, ["a", "b"]) == ["a", "b"]
    pred = (Z[:, 0] > 0).astype(int)
    low, high = evaluation.bootstrap_metric_ci("accuracy", "classification", y, pred, None, 2, n_boot=60, seed=1)
    assert low is None or low <= high + 1e-9
    dlow, dhigh, n = evaluation.bootstrap_difference_ci("accuracy", "classification", y, pred, np.zeros_like(pred), None, None, 2, n_boot=60, seed=1)
    assert n == len(y)


# --------------------------------------------------------------------------- #
# Narrative number guard and libraries
# --------------------------------------------------------------------------- #
def test_narrative_number_guard_rejects_invented_numbers():
    facts = {"test": {"metrics": {"accuracy": 0.95, "f1_macro": 0.9123}}, "rows": 120, "share_pct": 33.3}
    ok, bad = narrative.validate_llm_numbers("Accuracy is 0.95 and F1 is 0.9123 with 33.3% share.", facts)
    assert ok is True and bad == []
    ok2, bad2 = narrative.validate_llm_numbers("Accuracy is 0.97 and confidence is 99%.", facts)
    assert ok2 is False
    assert "0.97" in bad2 and "99" in bad2


def test_template_assistant_answers_from_facts():
    facts = {
        "model": {"name": "M", "version_no": 1, "algorithm": "random_forest", "selected_display_name": "Random Forest", "task_type": "classification", "target_column": "species", "primary_metric": "accuracy", "primary_reason": "Balanced classes"},
        "dataset": {"name": "iris", "version_no": 1, "rows": 150, "columns": 5, "quality_score": 95.0, "quality_grade": "A", "quality_items": [], "sensitive_columns": []},
        "training": {"preset": "quick", "seed": 42, "rows_used": 150, "features_used": 4},
        "comparison": [{"display_name": "Random Forest", "is_baseline": False, "status": "succeeded", "validation_primary": 0.9556, "cv_primary_mean": 0.95, "cv_primary_std": 0.01, "delta_vs_baseline": 0.6, "is_selected": True}, {"display_name": "Dummy", "is_baseline": True, "status": "succeeded", "validation_primary": 0.333, "cv_primary_mean": 0.33, "cv_primary_std": 0.0, "delta_vs_baseline": 0.0}],
        "validation": {"metrics": {"accuracy": 0.9556}, "rows": 22},
        "test": {"metrics": {"accuracy": 0.9583}, "primary": "accuracy", "primary_value": 0.9583, "primary_ci": [0.88, 1.0], "rows": 23},
        "explanation": {"method": "shap_tree", "method_label": "SHAP TreeExplainer", "sample_size": 100, "features": [{"feature": "petal_length", "display_name": "petal_length", "importance": 0.5, "share_pct": 45.0}], "caution": "Association not causation."},
        "warnings": [],
        "fairness": {},
        "predictions": {"count": 1, "batches": 0, "recent": []},
        "latest_prediction": {"output": {"prediction": "setosa", "model_estimated_probability": 0.99, "probabilities": {"setosa": 0.99, "versicolor": 0.005}}, "local_explanation": {"method_label": "SHAP", "base_value": 0.3, "contributions": [{"display_name": "petal_length", "value": 1.2, "direction": "positive", "contribution": 0.4}], "caution": "Association not causation."}},
        "limitations": ["Single split."],
        "model_extra": {},
    }
    facts["model"]["baseline_comparison"] = {"baseline_display_name": "Dummy", "baseline_validation": 0.333, "model_validation": 0.9556, "delta": 0.6226, "ci_low": 0.4, "ci_high": 0.8, "cv_mean": 0.95, "baseline_cv_mean": 0.33, "reliable": True, "rule": "rule"}
    for question, intent in [
        ("Which model performed better?", "model_comparison"),
        ("Why did my model predict this result?", "prediction_explanation"),
        ("Summarize my model", "summary"),
        ("How reliable is this model?", "limitations"),
        ("What are the most important features?", "feature_importance"),
    ]:
        result = narrative.answer_with_template(facts, question)
        assert result["intent"] == intent, question
        assert result["method"] == "template"
        assert result["ai_assisted"] is False
        assert len(result["answer"]) > 20


def test_library_versions_and_compatibility_guard():
    from app.core.errors import AppError
    from app.services.registry import check_compatibility

    versions = get_library_versions()
    assert "scikit-learn" in versions and "python" in versions
    check_compatibility(versions)  # current versions pass
    broken = dict(versions)
    broken["scikit-learn"] = "0.1.0"
    with pytest.raises(AppError) as exc:
        check_compatibility(broken)
    assert exc.value.code == "MODEL_INCOMPATIBLE"
