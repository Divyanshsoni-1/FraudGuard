"""Transaction Trend Analysis module for FraudGuard.

Computes temporal, monetary, risk-tier, and transaction-type trends strictly
from analysed transaction data without fabricating timestamps or altering
model predictions, Risk Scores, or Risk Categories.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
import pandas as pd

_DATETIME_NAME_HINTS: frozenset[str] = frozenset(
    {
        "timestamp",
        "datetime",
        "date",
        "time_stamp",
        "transaction_date",
        "trans_date_trans_time",
        "created_at",
        "event_time",
    }
)
_TYPE_CANDIDATES: tuple[str, ...] = ("type", "transaction_type", "tx_type", "category")


@dataclass(frozen=True)
class TemporalSpec:
    """Metadata describing the detected temporal column and trend readiness."""

    column: str | None
    kind: str  # "datetime", "sequence_time", "sequence_step", or "none"
    axis_label: str
    has_trend: bool
    is_constant: bool
    reason: str
    min_value: Any = None
    max_value: Any = None


def _coerce_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").astype("float64").replace([np.inf, -np.inf], np.nan)


def detect_amount_column(df: pd.DataFrame) -> str | None:
    """Return the exact Amount column name case-insensitively if uniquely present.

    Preserves the dataset's original column casing (e.g. ``'Amount'``, ``'amount'``,
    ``'AMOUNT'``). Returns ``None`` if no matching column exists or if multiple
    duplicate/ambiguous columns resolve to ``'amount'``.
    """
    if df is None or len(df.columns) == 0:
        return None
    matches = [str(c) for c in df.columns if str(c).strip().lower() == "amount"]
    if len(matches) != 1:
        return None
    return matches[0]


def detect_transaction_type_column(df: pd.DataFrame) -> str | None:
    """Return a valid transaction type column only when a known type schema exists."""
    if df is None or len(df.columns) == 0:
        return None
    lower_map = {str(c).strip().lower(): str(c) for c in df.columns}
    for candidate in _TYPE_CANDIDATES:
        if candidate in lower_map:
            col = lower_map[candidate]
            if df[col].dropna().astype(str).str.strip().ne("").any():
                return col
    return None


def detect_temporal_column(df: pd.DataFrame) -> TemporalSpec:
    """Detect genuine datetime, Credit Card 'Time', or PaySim 'step' temporal fields.

    Never converts plain integers ('Time' or 'step') into calendar dates and
    never silently maps unrelated columns as timestamps.
    """
    if df is None or df.empty:
        return TemporalSpec(
            column=None,
            kind="none",
            axis_label="Period",
            has_trend=False,
            is_constant=False,
            reason="Dataset contains no rows for temporal trend analysis.",
        )

    # 1a. Native datetime64 columns
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            valid = df[col].dropna()
            return _build_datetime_spec(str(col), valid)

    # 1b. Explicitly named datetime string columns (reject plain numeric columns)
    lower_map = {str(c).strip().lower(): str(c) for c in df.columns}
    for hint in _DATETIME_NAME_HINTS:
        if hint in lower_map:
            col = lower_map[hint]
            if pd.api.types.is_numeric_dtype(df[col]):
                continue
            parsed = pd.to_datetime(df[col], errors="coerce")
            non_null_raw = int(df[col].notna().sum())
            valid = parsed.dropna()
            if non_null_raw > 0 and len(valid) / non_null_raw >= 0.8:
                return _build_datetime_spec(col, valid)

    # 2. Credit Card schema: 'Time' (relative numeric sequence)
    time_col = "Time" if "Time" in df.columns else lower_map.get("time")
    if time_col is not None:
        return _build_numeric_temporal_spec(
            column=time_col,
            series=df[time_col],
            kind="sequence_time",
            axis_label="Relative Time Sequence (Time)",
        )

    # 3. PaySim schema: 'step' (relative step index)
    step_col = "step" if "step" in df.columns else lower_map.get("step")
    if step_col is not None:
        return _build_numeric_temporal_spec(
            column=step_col,
            series=df[step_col],
            kind="sequence_step",
            axis_label="Sequence Step (step)",
        )

    return TemporalSpec(
        column=None,
        kind="none",
        axis_label="Period",
        has_trend=False,
        is_constant=False,
        reason=(
            "No supported temporal field (datetime column, Credit Card 'Time', or PaySim 'step') "
            "was found in this dataset."
        ),
    )


def _build_datetime_spec(col: str, valid_dt: pd.Series) -> TemporalSpec:
    if len(valid_dt) < 2:
        return TemporalSpec(
            column=col,
            kind="datetime",
            axis_label=f"Datetime ({col})",
            has_trend=False,
            is_constant=len(valid_dt) == 1,
            reason=f"Column '{col}' has fewer than 2 valid datetime values for trend aggregation.",
        )
    min_dt = valid_dt.min()
    max_dt = valid_dt.max()
    if min_dt == max_dt:
        return TemporalSpec(
            column=col,
            kind="datetime",
            axis_label=f"Datetime ({col})",
            has_trend=False,
            is_constant=True,
            reason=f"Datetime column '{col}' is constant ({min_dt}); multiple periods require variation.",
            min_value=min_dt,
            max_value=max_dt,
        )
    return TemporalSpec(
        column=col,
        kind="datetime",
        axis_label=f"Datetime ({col})",
        has_trend=True,
        is_constant=False,
        reason="",
        min_value=min_dt,
        max_value=max_dt,
    )


def _build_numeric_temporal_spec(
    *,
    column: str,
    series: pd.Series,
    kind: str,
    axis_label: str,
) -> TemporalSpec:
    numeric = _coerce_numeric(series).dropna()
    if numeric.empty:
        return TemporalSpec(
            column=column,
            kind=kind,
            axis_label=axis_label,
            has_trend=False,
            is_constant=False,
            reason=f"Temporal column '{column}' contains no valid finite numeric values.",
        )
    if len(numeric) < 2:
        return TemporalSpec(
            column=column,
            kind=kind,
            axis_label=axis_label,
            has_trend=False,
            is_constant=True,
            reason=f"Temporal column '{column}' has fewer than 2 valid numeric observations.",
            min_value=float(numeric.min()),
            max_value=float(numeric.max()),
        )
    min_v = float(numeric.min())
    max_v = float(numeric.max())
    if max_v <= min_v:
        return TemporalSpec(
            column=column,
            kind=kind,
            axis_label=axis_label,
            has_trend=False,
            is_constant=True,
            reason=f"Temporal column '{column}' has constant value ({min_v:g}); multi-period trends require variation.",
            min_value=min_v,
            max_value=max_v,
        )
    return TemporalSpec(
        column=column,
        kind=kind,
        axis_label=axis_label,
        has_trend=True,
        is_constant=False,
        reason="",
        min_value=min_v,
        max_value=max_v,
    )


def filter_trend_data(
    df: pd.DataFrame | None,
    *,
    temporal_spec: TemporalSpec | None = None,
    temporal_range: tuple[Any, Any] | None = None,
    prediction: str = "All",
    risk_category: str = "All",
    transaction_type: str = "All",
    type_column: str | None = None,
) -> pd.DataFrame:
    """Apply time/step range, prediction, risk category, and type filters safely."""
    if df is None or df.empty:
        return pd.DataFrame(columns=df.columns if df is not None else [])

    filtered = df.copy()

    if (
        temporal_spec is not None
        and temporal_spec.has_trend
        and temporal_spec.column in filtered.columns
        and temporal_range is not None
        and len(temporal_range) == 2
    ):
        col = temporal_spec.column
        lo, hi = temporal_range
        if temporal_spec.kind == "datetime":
            dt_vals = pd.to_datetime(filtered[col], errors="coerce")
            filtered = filtered[(dt_vals >= pd.Timestamp(lo)) & (dt_vals <= pd.Timestamp(hi))]
        else:
            num_vals = _coerce_numeric(filtered[col])
            filtered = filtered[(num_vals >= float(lo)) & (num_vals <= float(hi))]

    if prediction != "All" and "Prediction" in filtered.columns:
        filtered = filtered[filtered["Prediction"] == prediction]

    if risk_category != "All" and "Risk Category" in filtered.columns:
        filtered = filtered[filtered["Risk Category"] == risk_category]

    if (
        transaction_type != "All"
        and type_column is not None
        and type_column in filtered.columns
    ):
        filtered = filtered[filtered[type_column].astype(str) == str(transaction_type)]

    return filtered


def compute_trend_kpis(
    df: pd.DataFrame | None,
    amount_col: str | None = None,
) -> dict[str, Any]:
    """Calculate dynamic summary KPIs strictly from filtered transaction rows."""
    if df is None or df.empty:
        return {
            "total_volume": 0,
            "fraud_count": 0,
            "normal_count": 0,
            "fraud_percentage": 0.0,
            "total_amount": None,
            "avg_amount": None,
            "avg_risk_score": None,
            "high_risk_count": 0,
            "critical_risk_count": 0,
        }

    total_volume = int(len(df))
    fraud_count = int((df["Prediction"] == "Fraud").sum()) if "Prediction" in df.columns else 0
    normal_count = int((df["Prediction"] == "Normal").sum()) if "Prediction" in df.columns else 0
    fraud_pct = round((fraud_count / total_volume) * 100.0, 2) if total_volume > 0 else 0.0

    resolved_amount_col = amount_col if amount_col in df.columns else detect_amount_column(df)
    total_amount = None
    avg_amount = None
    if resolved_amount_col is not None:
        valid_amt = _coerce_numeric(df[resolved_amount_col]).dropna()
        if not valid_amt.empty:
            total_amount = round(float(valid_amt.sum()), 2)
            avg_amount = round(float(valid_amt.mean()), 2)

    avg_risk_score = None
    if "Risk Score (0-100)" in df.columns:
        valid_rs = _coerce_numeric(df["Risk Score (0-100)"]).dropna()
        if not valid_rs.empty:
            avg_risk_score = round(float(valid_rs.mean()), 2)

    high_count = int((df["Risk Category"] == "High").sum()) if "Risk Category" in df.columns else 0
    critical_count = (
        int((df["Risk Category"] == "Critical").sum()) if "Risk Category" in df.columns else 0
    )

    return {
        "total_volume": total_volume,
        "fraud_count": fraud_count,
        "normal_count": normal_count,
        "fraud_percentage": fraud_pct,
        "total_amount": total_amount,
        "avg_amount": avg_amount,
        "avg_risk_score": avg_risk_score,
        "high_risk_count": high_count,
        "critical_risk_count": critical_count,
    }


def _format_interval_label(left: float, right: float, kind: str) -> str:
    prefix = "Step" if kind == "sequence_step" else "Time"
    if kind == "sequence_step":
        return f"{prefix} {int(round(left))}–{int(round(right))}"
    return f"{prefix} {left:,.0f}–{right:,.0f}"


def aggregate_time_trends(
    df: pd.DataFrame,
    temporal_spec: TemporalSpec,
    *,
    amount_col: str | None = None,
    num_bins: int = 10,
) -> pd.DataFrame:
    """Aggregate volume, predicted fraud rate, amounts, and risk categories across periods."""
    output_cols = [
        "Period",
        "Period Order",
        "Total Volume",
        "Predicted Fraud",
        "Predicted Normal",
        "Fraud Rate (%)",
        "Total Amount",
        "Avg Amount",
        "Avg Risk Score",
        "Critical",
        "High",
        "Medium",
        "Low",
    ]
    if df is None or df.empty or not temporal_spec.has_trend or temporal_spec.column not in df.columns:
        return pd.DataFrame(columns=output_cols)

    work = df.copy()
    col = temporal_spec.column
    resolved_amt_col = amount_col if amount_col in work.columns else detect_amount_column(work)

    if temporal_spec.kind == "datetime":
        work["_t_val"] = pd.to_datetime(work[col], errors="coerce")
        work = work.dropna(subset=["_t_val"])
        if work.empty:
            return pd.DataFrame(columns=output_cols)
        n_unique = int(work["_t_val"].nunique())
        if n_unique < 2 or float((work["_t_val"].max() - work["_t_val"].min()).total_seconds()) <= 0:
            return pd.DataFrame(columns=output_cols)
        bins = max(2, min(int(num_bins), n_unique))
        work["_bin"] = pd.cut(work["_t_val"], bins=bins, include_lowest=True)
        grouped_iter = sorted(work.groupby("_bin", observed=True), key=lambda kv: kv[0].left)
        label_fn = lambda iv: f"{iv.left.strftime('%Y-%m-%d %H:%M')} → {iv.right.strftime('%H:%M')}"
        order_fn = lambda iv: iv.left
    else:
        work["_t_val"] = _coerce_numeric(work[col])
        work = work.dropna(subset=["_t_val"])
        if work.empty:
            return pd.DataFrame(columns=output_cols)
        n_unique = int(work["_t_val"].nunique())
        if n_unique < 2 or float(work["_t_val"].max() - work["_t_val"].min()) <= 0.0:
            return pd.DataFrame(columns=output_cols)
        bins = max(2, min(int(num_bins), n_unique))
        work["_bin"] = pd.cut(work["_t_val"], bins=bins, include_lowest=True)
        grouped_iter = sorted(work.groupby("_bin", observed=True), key=lambda kv: kv[0].left)
        label_fn = lambda iv: _format_interval_label(float(iv.left), float(iv.right), temporal_spec.kind)
        order_fn = lambda iv: float(iv.mid)

    records: list[dict[str, Any]] = []
    for interval, sub in grouped_iter:
        if sub.empty:
            continue
        vol = int(len(sub))
        fraud_cnt = int((sub["Prediction"] == "Fraud").sum()) if "Prediction" in sub.columns else 0
        normal_cnt = int((sub["Prediction"] == "Normal").sum()) if "Prediction" in sub.columns else 0
        fraud_rate = round((fraud_cnt / vol) * 100.0, 2) if vol > 0 else 0.0

        total_amt = math.nan
        avg_amt = math.nan
        if resolved_amt_col is not None:
            valid_amt = _coerce_numeric(sub[resolved_amt_col]).dropna()
            if not valid_amt.empty:
                total_amt = round(float(valid_amt.sum()), 2)
                avg_amt = round(float(valid_amt.mean()), 2)

        avg_rs = math.nan
        if "Risk Score (0-100)" in sub.columns:
            valid_rs = _coerce_numeric(sub["Risk Score (0-100)"]).dropna()
            if not valid_rs.empty:
                avg_rs = round(float(valid_rs.mean()), 2)

        cats = sub["Risk Category"] if "Risk Category" in sub.columns else pd.Series([], dtype=str)
        records.append(
            {
                "Period": label_fn(interval),
                "Period Order": order_fn(interval),
                "Total Volume": vol,
                "Predicted Fraud": fraud_cnt,
                "Predicted Normal": normal_cnt,
                "Fraud Rate (%)": fraud_rate,
                "Total Amount": total_amt,
                "Avg Amount": avg_amt,
                "Avg Risk Score": avg_rs,
                "Critical": int((cats == "Critical").sum()),
                "High": int((cats == "High").sum()),
                "Medium": int((cats == "Medium").sum()),
                "Low": int((cats == "Low").sum()),
            }
        )

    if not records:
        return pd.DataFrame(columns=output_cols)
    return pd.DataFrame(records, columns=output_cols)


def aggregate_type_trends(
    df: pd.DataFrame,
    type_column: str | None,
    *,
    amount_col: str | None = None,
) -> pd.DataFrame:
    """Aggregate predicted fraud distribution across a valid transaction type column."""
    cols = [
        "Transaction Type",
        "Total Volume",
        "Predicted Fraud",
        "Predicted Normal",
        "Fraud Rate (%)",
        "Avg Risk Score",
        "Total Amount",
        "Avg Amount",
    ]
    if df is None or df.empty or type_column is None or type_column not in df.columns:
        return pd.DataFrame(columns=cols)

    resolved_amt = amount_col if amount_col in df.columns else detect_amount_column(df)
    work = df.copy()
    work["_type_clean"] = work[type_column].fillna("Missing").astype(str)

    records: list[dict[str, Any]] = []
    for t_val, sub in work.groupby("_type_clean", sort=False):
        vol = int(len(sub))
        fraud_cnt = int((sub["Prediction"] == "Fraud").sum()) if "Prediction" in sub.columns else 0
        normal_cnt = int((sub["Prediction"] == "Normal").sum()) if "Prediction" in sub.columns else 0
        fraud_rate = round((fraud_cnt / vol) * 100.0, 2) if vol > 0 else 0.0

        total_amt = math.nan
        avg_amt = math.nan
        if resolved_amt is not None:
            valid_amt = _coerce_numeric(sub[resolved_amt]).dropna()
            if not valid_amt.empty:
                total_amt = round(float(valid_amt.sum()), 2)
                avg_amt = round(float(valid_amt.mean()), 2)

        avg_rs = math.nan
        if "Risk Score (0-100)" in sub.columns:
            valid_rs = _coerce_numeric(sub["Risk Score (0-100)"]).dropna()
            if not valid_rs.empty:
                avg_rs = round(float(valid_rs.mean()), 2)

        records.append(
            {
                "Transaction Type": str(t_val),
                "Total Volume": vol,
                "Predicted Fraud": fraud_cnt,
                "Predicted Normal": normal_cnt,
                "Fraud Rate (%)": fraud_rate,
                "Avg Risk Score": avg_rs,
                "Total Amount": total_amt,
                "Avg Amount": avg_amt,
            }
        )

    out = pd.DataFrame(records, columns=cols)
    return out.sort_values(
        by=["Predicted Fraud", "Fraud Rate (%)", "Total Volume"],
        ascending=[False, False, False],
        ignore_index=True,
    )


def generate_trend_insights(
    trend_df: pd.DataFrame,
    type_df: pd.DataFrame | None = None,
    kpis: dict[str, Any] | None = None,
) -> list[str]:
    """Generate factual, non-causal insights strictly from observed trend aggregations.

    Always refers to flagged items as 'predicted fraud' (not confirmed fraud).
    """
    insights: list[str] = []
    if kpis is not None and kpis.get("total_volume", 0) == 0:
        return ["No transactions match the active filter criteria."]

    if trend_df is not None and not trend_df.empty:
        total_pred_fraud = int(trend_df["Predicted Fraud"].sum())
        if total_pred_fraud > 0:
            peak_cnt_row = trend_df.loc[trend_df["Predicted Fraud"].idxmax()]
            insights.append(
                f"Highest predicted fraud volume occurred in {peak_cnt_row['Period']} "
                f"({int(peak_cnt_row['Predicted Fraud'])} predicted fraud out of "
                f"{int(peak_cnt_row['Total Volume'])} transactions)."
            )
            peak_rate_row = trend_df.loc[trend_df["Fraud Rate (%)"].idxmax()]
            insights.append(
                f"Highest predicted fraud rate occurred in {peak_rate_row['Period']} "
                f"at {float(peak_rate_row['Fraud Rate (%)']):.2f}% "
                f"({int(peak_rate_row['Predicted Fraud'])}/{int(peak_rate_row['Total Volume'])})."
            )
        else:
            insights.append(
                "Zero transactions were classified as predicted fraud across the selected periods."
            )

        # Compare early half vs. late half average amount when finite
        valid_amt = trend_df["Avg Amount"].dropna()
        if len(valid_amt) >= 2:
            mid = len(trend_df) // 2
            early_amt = trend_df.iloc[:mid]["Avg Amount"].dropna()
            late_amt = trend_df.iloc[mid:]["Avg Amount"].dropna()
            if not early_amt.empty and not late_amt.empty:
                early_mean = float(early_amt.mean())
                late_mean = float(late_amt.mean())
                delta = late_mean - early_mean
                if early_mean > 0:
                    pct_chg = (delta / early_mean) * 100.0
                    direction = "increased" if delta > 0 else "decreased" if delta < 0 else "remained unchanged"
                    if abs(delta) < 0.01:
                        insights.append(
                            f"Average transaction amount remained nearly unchanged across the sequence ({late_mean:,.2f})."
                        )
                    else:
                        insights.append(
                            f"Average transaction amount {direction} by {abs(pct_chg):.1f}% "
                            f"from {early_mean:,.2f} in earlier periods to {late_mean:,.2f} in later periods."
                        )

        # Compare early half vs. late half Critical risk transactions
        if len(trend_df) >= 2 and int(trend_df["Critical"].sum()) > 0:
            mid = len(trend_df) // 2
            early_crit = int(trend_df.iloc[:mid]["Critical"].sum())
            late_crit = int(trend_df.iloc[mid:]["Critical"].sum())
            if late_crit > early_crit:
                insights.append(
                    f"Critical risk transactions grew from {early_crit} in the first half of periods "
                    f"to {late_crit} in the second half."
                )
            elif late_crit < early_crit:
                insights.append(
                    f"Critical risk transactions declined from {early_crit} in the first half of periods "
                    f"to {late_crit} in the second half."
                )
            else:
                insights.append(
                    f"Critical risk count was evenly split ({early_crit} vs. {late_crit}) across early and late periods."
                )

    if type_df is not None and not type_df.empty:
        fraud_types = type_df[type_df["Predicted Fraud"] > 0]
        if not fraud_types.empty:
            top_type = fraud_types.iloc[0]
            insights.append(
                f"Most frequent transaction type among predicted frauds is '{top_type['Transaction Type']}' "
                f"({int(top_type['Predicted Fraud'])} predicted fraud cases; "
                f"{float(top_type['Fraud Rate (%)']):.2f}% within-type rate)."
            )

    if not insights:
        insights.append("Insufficient multi-period variation to compute sequential trend comparisons.")
    return insights


def extract_transaction_type_options(
    df: pd.DataFrame | None,
    type_column: str | None = None,
) -> list[str]:
    """Return sorted unique non-empty transaction type labels without UI dependencies."""
    if df is None or df.empty:
        return []
    resolved_type_col = type_column if type_column in df.columns else detect_transaction_type_column(df)
    if resolved_type_col is None or resolved_type_col not in df.columns:
        return []
    values = df[resolved_type_col].dropna().astype(str).tolist()
    return sorted({v for v in values if v.strip()})


def get_temporal_range_bounds(temporal_spec: TemporalSpec) -> tuple[Any, Any] | None:
    """Return UI-agnostic (min, max) bounds for an active temporal specification."""
    if (
        not temporal_spec.has_trend
        or temporal_spec.min_value is None
        or temporal_spec.max_value is None
    ):
        return None
    if temporal_spec.kind == "datetime":
        return (
            pd.Timestamp(temporal_spec.min_value).to_pydatetime(),
            pd.Timestamp(temporal_spec.max_value).to_pydatetime(),
        )
    return float(temporal_spec.min_value), float(temporal_spec.max_value)


def analyze_transaction_trends(
    df: pd.DataFrame | None,
    *,
    temporal_range: tuple[Any, Any] | None = None,
    prediction: str = "All",
    risk_category: str = "All",
    transaction_type: str = "All",
    num_bins: int = 10,
) -> dict[str, Any]:
    """Run complete decoupled trend detection, filtering, aggregation, and insights."""
    temporal_spec = detect_temporal_column(df)
    amount_col = detect_amount_column(df)
    type_col = detect_transaction_type_column(df)
    type_options = extract_transaction_type_options(df, type_col)
    temporal_bounds = get_temporal_range_bounds(temporal_spec)

    filtered = filter_trend_data(
        df,
        temporal_spec=temporal_spec,
        temporal_range=temporal_range,
        prediction=prediction,
        risk_category=risk_category,
        transaction_type=transaction_type,
        type_column=type_col,
    )
    kpis = compute_trend_kpis(filtered, amount_col=amount_col)
    trend_df = aggregate_time_trends(
        filtered,
        temporal_spec,
        amount_col=amount_col,
        num_bins=int(num_bins),
    )
    type_df = aggregate_type_trends(filtered, type_col, amount_col=amount_col)
    insights = generate_trend_insights(trend_df, type_df=type_df, kpis=kpis)
    has_amount_trend = bool(
        amount_col is not None and not trend_df.empty and trend_df["Avg Amount"].notna().any()
    )

    return {
        "temporal_spec": temporal_spec,
        "amount_column": amount_col,
        "type_column": type_col,
        "type_options": type_options,
        "temporal_bounds": temporal_bounds,
        "filtered_df": filtered,
        "kpis": kpis,
        "trend_df": trend_df,
        "type_df": type_df,
        "insights": insights,
        "has_amount_trend": has_amount_trend,
    }
