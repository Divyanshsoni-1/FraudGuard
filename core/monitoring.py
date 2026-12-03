"""Alert generation, workflow management, and filtering for FraudGuard Monitoring Center.

Generates alerts deterministically from FraudGuard's Random Forest predictions
and Risk Category outputs without altering model predictions, Risk Scores,
or Risk Categories. Alert state is designed for in-session Streamlit state
management (not persistent external database storage).
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Callable

import pandas as pd

ALERT_STATUSES: tuple[str, ...] = (
    "New",
    "Under Review",
    "Escalated",
    "Resolved – Confirmed Fraud",
    "Resolved – Legitimate",
)

RESOLVED_STATUSES: frozenset[str] = frozenset(
    {"Resolved – Confirmed Fraud", "Resolved – Legitimate"}
)

SEVERITY_ORDER: dict[str, int] = {
    "Critical": 0,
    "High": 1,
    "Watch": 2,
}

ALERT_COLUMNS: list[str] = [
    "Alert ID",
    "Transaction ID",
    "Severity",
    "Prediction",
    "Fraud Probability (%)",
    "Risk Score (0-100)",
    "Risk Category",
    "Alert Reason",
    "Alert Status",
    "Creation Time",
]


def classify_alert_severity(prediction: str, risk_category: str) -> str | None:
    """Determine alert severity from Prediction and Risk Category.

    Rules:
      - Critical: Prediction == 'Fraud' AND Risk Category == 'Critical'
      - High    : Prediction == 'Fraud' OR Risk Category == 'High'
      - Watch   : Risk Category == 'Medium'
      - None    : Low-risk Normal transactions do not generate alerts.
    """
    pred = str(prediction).strip()
    cat = str(risk_category).strip()

    if pred == "Fraud" and cat == "Critical":
        return "Critical"
    if pred == "Fraud" or cat == "High":
        return "High"
    if cat == "Medium":
        return "Watch"
    return None


def _build_alert_reason(
    severity: str,
    prediction: str,
    prob_pct: float,
    risk_score: float,
    risk_category: str,
) -> str:
    """Build a truthful, non-fabricated alert reason from actual row outputs."""
    if severity == "Critical":
        return (
            f"Prediction is Fraud ({prob_pct:.2f}%) and Risk Category is Critical "
            f"(Risk Score {risk_score:.2f}/100)."
        )
    if severity == "High":
        if prediction == "Fraud" and risk_category == "High":
            return (
                f"Prediction is Fraud ({prob_pct:.2f}%) and Risk Category is High "
                f"(Risk Score {risk_score:.2f}/100)."
            )
        if prediction == "Fraud":
            return (
                f"Prediction is Fraud ({prob_pct:.2f}% >= active classification threshold; "
                f"Risk Score {risk_score:.2f}/100)."
            )
        return (
            f"Risk Category is High (Risk Score {risk_score:.2f}/100; "
            f"model probability {prob_pct:.2f}%)."
        )
    return (
        f"Risk Category is Medium (Risk Score {risk_score:.2f}/100; "
        f"model probability {prob_pct:.2f}%) for analyst monitoring."
    )


def _empty_alerts_df() -> pd.DataFrame:
    return pd.DataFrame(columns=ALERT_COLUMNS)


def sync_alerts_with_results(
    results_df: pd.DataFrame | None,
    existing_alerts: pd.DataFrame | None = None,
    *,
    now_fn: Callable[[], datetime] | None = None,
) -> pd.DataFrame:
    """Generate or synchronize alerts from analysed transaction results without duplicates.

    Existing alerts (keyed by Transaction ID) keep their Alert ID, Alert Status,
    and Creation Time across Streamlit reruns and threshold adjustments, while
    reflecting updated Prediction / Severity / Reason if the threshold changed.
    """
    if results_df is None or results_df.empty:
        return _empty_alerts_df()

    required = {
        "Transaction ID",
        "Prediction",
        "Fraud Probability (%)",
        "Risk Score (0-100)",
        "Risk Category",
    }
    missing = [col for col in required if col not in results_df.columns]
    if missing:
        raise ValueError("Missing required results columns for alerts: " + ", ".join(missing))

    clock = now_fn or datetime.now
    existing_by_tx: dict[int, dict[str, Any]] = {}
    used_ids: set[str] = set()

    if existing_alerts is not None and not existing_alerts.empty:
        for _, row in existing_alerts.iterrows():
            tx_id = int(row["Transaction ID"])
            existing_by_tx[tx_id] = row.to_dict()
            used_ids.add(str(row["Alert ID"]))

    next_seq = 1
    rows: list[dict[str, Any]] = []
    seen_tx_ids: set[int] = set()

    for _, tx in results_df.iterrows():
        tx_id = int(tx["Transaction ID"])
        if tx_id in seen_tx_ids:
            continue
        seen_tx_ids.add(tx_id)

        prediction = str(tx["Prediction"])
        prob_pct = float(tx["Fraud Probability (%)"])
        risk_score = float(tx["Risk Score (0-100)"])
        risk_category = str(tx["Risk Category"])

        severity = classify_alert_severity(prediction, risk_category)
        prior = existing_by_tx.get(tx_id)

        if severity is None:
            # Preserve prior analyst-triaged alerts; drop untouched 'New' alerts if no longer triggered.
            if prior is not None and prior.get("Alert Status") != "New":
                updated = dict(prior)
                updated["Prediction"] = prediction
                updated["Fraud Probability (%)"] = round(prob_pct, 2)
                updated["Risk Score (0-100)"] = round(risk_score, 2)
                updated["Risk Category"] = risk_category
                rows.append(updated)
            continue

        reason = _build_alert_reason(severity, prediction, prob_pct, risk_score, risk_category)
        if prior is not None:
            alert_id = str(prior["Alert ID"])
            alert_status = str(prior["Alert Status"])
            creation_time = str(prior["Creation Time"])
        else:
            candidate_id = f"ALT-{tx_id:04d}"
            while candidate_id in used_ids:
                candidate_id = f"ALT-{tx_id:04d}-{next_seq}"
                next_seq += 1
            used_ids.add(candidate_id)
            alert_id = candidate_id
            alert_status = "New"
            creation_time = clock().strftime("%Y-%m-%d %H:%M:%S")

        rows.append(
            {
                "Alert ID": alert_id,
                "Transaction ID": tx_id,
                "Severity": severity,
                "Prediction": prediction,
                "Fraud Probability (%)": round(prob_pct, 2),
                "Risk Score (0-100)": round(risk_score, 2),
                "Risk Category": risk_category,
                "Alert Reason": reason,
                "Alert Status": alert_status,
                "Creation Time": creation_time,
            }
        )

    if not rows:
        return _empty_alerts_df()

    return pd.DataFrame(rows, columns=ALERT_COLUMNS)


def update_alert_status(
    alerts_df: pd.DataFrame,
    alert_id: str,
    action: str,
) -> pd.DataFrame:
    """Apply a workflow action ('review', 'escalate', 'resolve_fraud', 'resolve_legitimate', 'reopen')."""
    if alerts_df is None or alerts_df.empty:
        raise ValueError("No alerts available to update.")

    target_mask = alerts_df["Alert ID"].astype(str) == str(alert_id)
    if not target_mask.any():
        raise ValueError(f"Alert ID '{alert_id}' not found.")

    action_map = {
        "review": "Under Review",
        "escalate": "Escalated",
        "resolve_fraud": "Resolved – Confirmed Fraud",
        "resolve_legitimate": "Resolved – Legitimate",
        "reopen": "Under Review",
    }
    if action not in action_map:
        raise ValueError(f"Unsupported alert workflow action: {action!r}.")

    updated = alerts_df.copy()
    current_status = str(updated.loc[target_mask, "Alert Status"].iloc[0])
    if action == "reopen" and current_status not in RESOLVED_STATUSES and current_status != "Escalated":
        raise ValueError("Only Resolved or Escalated alerts can be reopened.")

    updated.loc[target_mask, "Alert Status"] = action_map[action]
    return updated


def compute_monitoring_kpis(
    results_df: pd.DataFrame | None,
    alerts_df: pd.DataFrame | None,
) -> dict[str, int]:
    """Compute real-time Monitoring Center KPIs from results and alerts."""
    total_monitored = int(len(results_df)) if results_df is not None else 0
    if alerts_df is None or alerts_df.empty:
        return {
            "total_transactions_monitored": total_monitored,
            "total_alerts": 0,
            "critical_alerts": 0,
            "high_alerts": 0,
            "under_review": 0,
            "resolved_alerts": 0,
        }

    return {
        "total_transactions_monitored": total_monitored,
        "total_alerts": int(len(alerts_df)),
        "critical_alerts": int((alerts_df["Severity"] == "Critical").sum()),
        "high_alerts": int((alerts_df["Severity"] == "High").sum()),
        "under_review": int((alerts_df["Alert Status"] == "Under Review").sum()),
        "resolved_alerts": int(alerts_df["Alert Status"].isin(RESOLVED_STATUSES).sum()),
    }


def filter_and_sort_alerts(
    alerts_df: pd.DataFrame | None,
    *,
    severity: str = "All",
    status: str = "All",
    tx_query: str = "",
    prediction: str = "All",
    risk_category: str = "All",
    sort_by: str = "Highest Risk Score",
) -> pd.DataFrame:
    """Filter and sort alerts safely without mutating the source alerts DataFrame."""
    if alerts_df is None or alerts_df.empty:
        return _empty_alerts_df()

    filtered = alerts_df.copy()
    if severity != "All":
        filtered = filtered[filtered["Severity"] == severity]
    if status != "All":
        filtered = filtered[filtered["Alert Status"] == status]
    if prediction != "All":
        filtered = filtered[filtered["Prediction"] == prediction]
    if risk_category != "All":
        filtered = filtered[filtered["Risk Category"] == risk_category]

    query = tx_query.strip().lower()
    if query:
        mask = (
            filtered["Transaction ID"].astype(str).str.lower().str.contains(query, regex=False)
            | filtered["Alert ID"].astype(str).str.lower().str.contains(query, regex=False)
        )
        filtered = filtered[mask]

    if sort_by == "Newest Alert":
        filtered = filtered.sort_values(
            by=["Creation Time", "Transaction ID"],
            ascending=[False, False],
            kind="mergesort",
        )
    else:
        filtered["_sev_rank"] = filtered["Severity"].map(lambda s: SEVERITY_ORDER.get(s, 99))
        filtered = filtered.sort_values(
            by=["Risk Score (0-100)", "_sev_rank", "Transaction ID"],
            ascending=[False, True, True],
            kind="mergesort",
        ).drop(columns=["_sev_rank"])

    return filtered.reset_index(drop=True)
