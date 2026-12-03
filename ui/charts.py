"""Interactive Plotly visualizations for FraudGuard."""

import pandas as pd
import plotly.graph_objects as go


_LAYOUT_BASE = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Inter, sans-serif", color="#E4E4E7", size=12),
    margin=dict(l=16, r=16, t=28, b=16),
)


def build_distribution_donut(normal_count: int, fraud_count: int) -> go.Figure:
    """Create a dark fintech donut chart of Normal vs Fraud transactions."""
    total = normal_count + fraud_count
    fig = go.Figure(
        data=[
            go.Pie(
                labels=["Normal", "Fraud"],
                values=[normal_count, fraud_count],
                hole=0.66,
                marker=dict(
                    colors=["#10B981", "#FF5A5F"],
                    line=dict(color="#09090D", width=2),
                ),
                textinfo="percent+label",
                textfont=dict(color="#FFFFFF", size=12),
                hovertemplate="<b>%{label}</b><br>Count: %{value}<br>Share: %{percent}<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        **_LAYOUT_BASE,
        height=320,
        showlegend=True,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=-0.12,
            xanchor="center",
            x=0.5,
            font=dict(color="#D4D4D8"),
        ),
        annotations=[
            dict(
                text=f"<b>{total}</b><br><span style='font-size:11px;color:#A1A1AA'>Total</span>",
                x=0.5,
                y=0.5,
                font=dict(size=20, color="#FFFFFF", family="JetBrains Mono, monospace"),
                showarrow=False,
            )
        ],
    )
    return fig


def build_probability_chart(results: pd.DataFrame, threshold: float) -> go.Figure:
    """Create an interactive bar/scatter probability chart per Transaction ID with threshold line."""
    colors = [
        "#FF5A5F" if pred == "Fraud" else "#3F3F46"
        for pred in results["Prediction"]
    ]
    has_amount = "Amount" in results.columns
    if has_amount:
        custom_arr = results[["Prediction", "Risk Level", "Amount"]].to_numpy()
        hover_tmpl = (
            "<b>Tx #%{x}</b><br>"
            "Probability: %{y:.2f}%<br>"
            "Prediction: %{customdata[0]}<br>"
            "Risk: %{customdata[1]}<br>"
            "Amount: %{customdata[2]:.2f}<extra></extra>"
        )
    else:
        custom_arr = results[["Prediction", "Risk Level"]].to_numpy()
        hover_tmpl = (
            "<b>Tx #%{x}</b><br>"
            "Probability: %{y:.2f}%<br>"
            "Prediction: %{customdata[0]}<br>"
            "Risk: %{customdata[1]}<extra></extra>"
        )

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=results["Transaction ID"],
            y=results["Fraud Probability (%)"],
            marker=dict(color=colors, line=dict(width=0)),
            customdata=custom_arr,
            hovertemplate=hover_tmpl,
            name="Fraud Probability (%)",
        )
    )
    threshold_pct = threshold * 100.0
    fig.add_hline(
        y=threshold_pct,
        line_dash="dash",
        line_color="#FB7185",
        line_width=1.5,
        annotation_text=f"Threshold ({threshold_pct:.0f}%)",
        annotation_position="top right",
        annotation_font=dict(color="#FDA4AF", size=11),
    )
    fig.update_layout(
        **_LAYOUT_BASE,
        height=320,
        xaxis=dict(
            title="Transaction ID",
            gridcolor="rgba(255,255,255,0.05)",
            zeroline=False,
        ),
        yaxis=dict(
            title="Fraud Probability (%)",
            range=[0, 105],
            gridcolor="rgba(255,255,255,0.06)",
            zeroline=False,
        ),
    )
    return fig


def build_feature_importance_chart(
    features: list[str], importances, top_n: int = 15
) -> go.Figure:
    """Create a horizontal bar chart of top screening model feature importances."""
    df = (
        pd.DataFrame({"Feature": features, "Importance": importances})
        .sort_values("Importance", ascending=False)
        .head(top_n)
        .iloc[::-1]
    )
    fig = go.Figure(
        data=[
            go.Bar(
                x=df["Importance"],
                y=df["Feature"],
                orientation="h",
                marker=dict(
                    color=df["Importance"],
                    colorscale=[[0.0, "#7F1D1D"], [0.5, "#E11D48"], [1.0, "#FF5A5F"]],
                ),
                hovertemplate="<b>%{y}</b><br>Importance: %{x:.4f}<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        **_LAYOUT_BASE,
        height=420,
        xaxis=dict(
            title="Relative Importance",
            gridcolor="rgba(255,255,255,0.06)",
            zeroline=False,
        ),
        yaxis=dict(title="", gridcolor="rgba(255,255,255,0.03)"),
    )
    return fig


def build_amount_vs_probability_scatter(
    results: pd.DataFrame, threshold: float
) -> go.Figure:
    """Create an interactive scatter plot of transaction Amount vs Fraud Probability (%)."""
    fig = go.Figure()
    for label, color in [("Normal", "#10B981"), ("Fraud", "#FF5A5F")]:
        subset = results[results["Prediction"] == label]
        if subset.empty:
            continue
        fig.add_trace(
            go.Scatter(
                x=subset["Amount"],
                y=subset["Fraud Probability (%)"],
                mode="markers",
                name=label,
                marker=dict(
                    color=color,
                    size=9 if label == "Fraud" else 6,
                    opacity=0.88 if label == "Fraud" else 0.55,
                    line=dict(color="#050507", width=0.8),
                ),
                customdata=subset[["Transaction ID", "Risk Level"]].to_numpy(),
                hovertemplate=(
                    "<b>Tx #%{customdata[0]}</b><br>"
                    "Amount: %{x:.2f}<br>"
                    "Probability: %{y:.2f}%<br>"
                    "Risk: %{customdata[1]}<extra></extra>"
                ),
            )
        )
    fig.add_hline(
        y=threshold * 100.0,
        line_dash="dash",
        line_color="#FB7185",
        line_width=1.4,
    )
    fig.update_layout(
        **_LAYOUT_BASE,
        height=340,
        xaxis=dict(
            title="Transaction Amount",
            gridcolor="rgba(255,255,255,0.06)",
            zeroline=False,
        ),
        yaxis=dict(
            title="Fraud Probability (%)",
            range=[-3, 105],
            gridcolor="rgba(255,255,255,0.06)",
            zeroline=False,
        ),
        legend=dict(orientation="h", y=1.08, x=0),
    )
    return fig


def build_transaction_feature_profile(
    row: pd.Series, feature_names: list[str]
) -> go.Figure:
    """Show the top 10 largest-magnitude PCA/numeric features for a single transaction."""
    pca_cols = [c for c in feature_names if c not in ("Time", "Amount")]
    values = pd.Series({c: float(row[c]) for c in pca_cols})
    top_cols = values.abs().sort_values(ascending=False).head(10).index
    ordered = values[top_cols].iloc[::-1]

    colors = ["#FF5A5F" if val < 0 else "#FB7185" for val in ordered.values]
    fig = go.Figure(
        data=[
            go.Bar(
                x=ordered.values,
                y=ordered.index,
                orientation="h",
                marker=dict(color=colors),
                hovertemplate="<b>%{y}</b>: %{x:.4f}<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        **_LAYOUT_BASE,
        height=300,
        xaxis=dict(
            title="Feature Value (PCA Component)",
            gridcolor="rgba(255,255,255,0.06)",
            zerolinecolor="rgba(255,255,255,0.18)",
        ),
        yaxis=dict(title=""),
    )
    return fig


def build_missing_values_chart(missing_values: dict) -> go.Figure:
    """Create a horizontal bar chart of columns with missing values (%)."""
    rows = [
        {"Column": col, "Missing (%)": info["missing_percentage"]}
        for col, info in missing_values.items()
        if info["missing_count"] > 0
    ]
    df = pd.DataFrame(rows).sort_values("Missing (%)", ascending=True).tail(15)
    fig = go.Figure(
        data=[
            go.Bar(
                x=df["Missing (%)"],
                y=df["Column"],
                orientation="h",
                marker=dict(color="#FF5A5F"),
                hovertemplate="<b>%{y}</b><br>Missing: %{x:.2f}%<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        **_LAYOUT_BASE,
        height=300,
        xaxis=dict(
            title="Missing Values (%)",
            range=[0, 105],
            gridcolor="rgba(255,255,255,0.06)",
            zeroline=False,
        ),
        yaxis=dict(title=""),
    )
    return fig


def build_outlier_rates_chart(iqr_outliers: dict, top_n: int = 12) -> go.Figure:
    """Create a horizontal bar chart of top numeric columns by IQR outlier percentage."""
    rows = [
        {
            "Column": col,
            "Outlier (%)": info["outlier_percentage"],
            "Count": info["outlier_count"],
        }
        for col, info in iqr_outliers.items()
        if info["outlier_count"] > 0
    ]
    df = pd.DataFrame(rows).sort_values("Outlier (%)", ascending=False).head(top_n).iloc[::-1]
    fig = go.Figure(
        data=[
            go.Bar(
                x=df["Outlier (%)"],
                y=df["Column"],
                orientation="h",
                customdata=df["Count"],
                marker=dict(
                    color=df["Outlier (%)"],
                    colorscale=[[0.0, "#7F1D1D"], [0.5, "#E11D48"], [1.0, "#FF5A5F"]],
                ),
                hovertemplate=(
                    "<b>%{y}</b><br>Outliers: %{x:.2f}% (%{customdata:,} rows)<extra></extra>"
                ),
            )
        ]
    )
    fig.update_layout(
        **_LAYOUT_BASE,
        height=320,
        xaxis=dict(
            title="IQR Outlier Rate (%)",
            gridcolor="rgba(255,255,255,0.06)",
            zeroline=False,
        ),
        yaxis=dict(title=""),
    )
    return fig


def build_target_imbalance_donut(class_distribution: dict) -> go.Figure:
    """Create a dark fintech donut chart for detected target class distribution."""
    labels = list(class_distribution.keys())
    values = [info["count"] for info in class_distribution.values()]
    total = sum(values)
    palette = ["#10B981", "#FF5A5F", "#F59E0B", "#FB7185", "#71717A"]
    colors = [palette[i % len(palette)] for i in range(len(labels))]

    fig = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=values,
                hole=0.64,
                marker=dict(colors=colors, line=dict(color="#09090D", width=2)),
                textinfo="percent+label",
                textfont=dict(color="#FFFFFF", size=12),
                hovertemplate="<b>Class %{label}</b><br>Count: %{value:,}<br>Share: %{percent}<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        **_LAYOUT_BASE,
        height=300,
        showlegend=True,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=-0.14,
            xanchor="center",
            x=0.5,
            font=dict(color="#D4D4D8"),
        ),
        annotations=[
            dict(
                text=f"<b>{total:,}</b><br><span style='font-size:11px;color:#A1A1AA'>Labeled</span>",
                x=0.5,
                y=0.5,
                font=dict(size=18, color="#FFFFFF", family="JetBrains Mono, monospace"),
                showarrow=False,
            )
        ],
    )
    return fig


def build_risk_category_chart(results: pd.DataFrame) -> go.Figure:
    """Create a 4-tier Risk Category distribution bar chart (Low, Medium, High, Critical)."""
    order = ["Low", "Medium", "High", "Critical"]
    colors = {
        "Low": "#10B981",
        "Medium": "#F59E0B",
        "High": "#FF5A5F",
        "Critical": "#E11D48",
    }
    counts = results["Risk Category"].value_counts().to_dict()
    y_vals = [int(counts.get(cat, 0)) for cat in order]

    fig = go.Figure(
        data=[
            go.Bar(
                x=order,
                y=y_vals,
                marker=dict(color=[colors[c] for c in order], line=dict(width=0)),
                text=y_vals,
                textposition="auto",
                textfont=dict(color="#FFFFFF", family="JetBrains Mono, monospace"),
                hovertemplate="<b>%{x} Risk</b><br>Transactions: %{y:,}<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        **_LAYOUT_BASE,
        height=300,
        xaxis=dict(title="Risk Category", gridcolor="rgba(255,255,255,0.03)"),
        yaxis=dict(
            title="Transactions",
            gridcolor="rgba(255,255,255,0.06)",
            zeroline=False,
        ),
    )
    return fig


def build_risk_score_vs_probability_chart(
    results: pd.DataFrame, threshold: float
) -> go.Figure:
    """Plot Model Fraud Probability (%) vs. Advanced Risk Score (0-100) by Risk Category."""
    palette = {
        "Low": "#10B981",
        "Medium": "#F59E0B",
        "High": "#FF5A5F",
        "Critical": "#E11D48",
    }
    fig = go.Figure()
    for category in ["Low", "Medium", "High", "Critical"]:
        subset = results[results["Risk Category"] == category]
        if subset.empty:
            continue
        fig.add_trace(
            go.Scatter(
                x=subset["Fraud Probability (%)"],
                y=subset["Risk Score (0-100)"],
                mode="markers",
                name=category,
                marker=dict(
                    color=palette[category],
                    size=9 if category in ("High", "Critical") else 7,
                    opacity=0.85,
                    line=dict(color="#050507", width=0.8),
                ),
                customdata=subset[["Transaction ID", "Prediction", "Active Indicators"]].to_numpy(),
                hovertemplate=(
                    "<b>Tx #%{customdata[0]}</b><br>"
                    "Model Probability: %{x:.2f}%<br>"
                    "Risk Score: %{y:.2f}/100<br>"
                    "Prediction: %{customdata[1]}<br>"
                    "Indicators: %{customdata[2]}<extra></extra>"
                ),
            )
        )

    threshold_pct = threshold * 100.0
    fig.add_vline(
        x=threshold_pct,
        line_dash="dash",
        line_color="#FB7185",
        line_width=1.4,
        annotation_text=f"Threshold ({threshold_pct:.0f}%)",
        annotation_position="top left",
        annotation_font=dict(color="#FDA4AF", size=11),
    )
    fig.update_layout(
        **_LAYOUT_BASE,
        height=300,
        xaxis=dict(
            title="Model Fraud Probability (%)",
            range=[-3, 105],
            gridcolor="rgba(255,255,255,0.06)",
            zeroline=False,
        ),
        yaxis=dict(
            title="Risk Score (0–100)",
            range=[-3, 105],
            gridcolor="rgba(255,255,255,0.06)",
            zeroline=False,
        ),
        legend=dict(orientation="h", y=1.12, x=0),
    )
    return fig


def build_global_shap_chart(importance_df: pd.DataFrame, top_n: int = 15) -> go.Figure:
    """Create a ranked horizontal bar chart of global mean |SHAP| feature importance."""
    df = importance_df.head(top_n).iloc[::-1]
    fig = go.Figure(
        data=[
            go.Bar(
                x=df["Mean |SHAP|"],
                y=df["Feature"],
                orientation="h",
                customdata=df[["Mean Signed SHAP", "Average Direction"]].to_numpy(),
                marker=dict(
                    color=df["Mean |SHAP|"],
                    colorscale=[[0.0, "#7F1D1D"], [0.5, "#E11D48"], [1.0, "#FF5A5F"]],
                ),
                hovertemplate=(
                    "<b>%{y}</b><br>"
                    "Mean |SHAP|: %{x:.5f}<br>"
                    "Mean Signed SHAP: %{customdata[0]:+.5f}<br>"
                    "Tendency: %{customdata[1]}<extra></extra>"
                ),
            )
        ]
    )
    fig.update_layout(
        **_LAYOUT_BASE,
        height=420,
        xaxis=dict(
            title="Mean |SHAP Value| (Impact on Fraud Probability)",
            gridcolor="rgba(255,255,255,0.06)",
            zeroline=False,
        ),
        yaxis=dict(title="", gridcolor="rgba(255,255,255,0.03)"),
    )
    return fig


def build_local_shap_chart(contributions_df: pd.DataFrame, top_n: int = 12) -> go.Figure:
    """Create a diverging bar chart of positive (Fraud) and negative (Normal) SHAP values."""
    df = contributions_df.head(top_n).iloc[::-1]
    colors = [
        "#FF5A5F" if val > 0 else "#10B981" if val < 0 else "#71717A"
        for val in df["SHAP Value"]
    ]
    fig = go.Figure(
        data=[
            go.Bar(
                x=df["SHAP Value"],
                y=df["Feature"],
                orientation="h",
                marker=dict(color=colors, line=dict(width=0)),
                customdata=df[["Raw Value", "Model Input (Scaled)", "Direction"]].to_numpy(),
                hovertemplate=(
                    "<b>%{y}</b><br>"
                    "SHAP Contribution: %{x:+.5f}<br>"
                    "Direction: %{customdata[2]}<br>"
                    "Raw Value: %{customdata[0]:.4f}<br>"
                    "Model Input (Scaled): %{customdata[1]:.4f}<extra></extra>"
                ),
            )
        ]
    )
    fig.add_vline(
        x=0.0,
        line_color="rgba(255,255,255,0.28)",
        line_width=1.2,
    )
    fig.update_layout(
        **_LAYOUT_BASE,
        height=390,
        xaxis=dict(
            title="SHAP Contribution (← Towards Normal | Towards Fraud →)",
            gridcolor="rgba(255,255,255,0.06)",
            zeroline=False,
        ),
        yaxis=dict(title="", gridcolor="rgba(255,255,255,0.03)"),
    )
    return fig


def build_alert_severity_chart(alerts_df: pd.DataFrame) -> go.Figure:
    """Create a dark fintech bar chart of Alert Severity counts (Critical, High, Watch)."""
    order = ["Critical", "High", "Watch"]
    colors = {"Critical": "#E11D48", "High": "#FF5A5F", "Watch": "#F59E0B"}
    counts = alerts_df["Severity"].value_counts().to_dict() if not alerts_df.empty else {}
    y_vals = [int(counts.get(sev, 0)) for sev in order]

    fig = go.Figure(
        data=[
            go.Bar(
                x=order,
                y=y_vals,
                marker=dict(color=[colors[s] for s in order], line=dict(width=0)),
                text=y_vals,
                textposition="auto",
                textfont=dict(color="#FFFFFF", family="JetBrains Mono, monospace"),
                hovertemplate="<b>%{x} Alerts</b><br>Count: %{y:,}<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        **_LAYOUT_BASE,
        height=300,
        xaxis=dict(title="Severity", gridcolor="rgba(255,255,255,0.03)"),
        yaxis=dict(title="Alerts", gridcolor="rgba(255,255,255,0.06)", zeroline=False),
    )
    return fig


def build_alert_status_chart(alerts_df: pd.DataFrame) -> go.Figure:
    """Create a horizontal bar chart of Alert Status distribution."""
    order = [
        "New",
        "Under Review",
        "Escalated",
        "Resolved – Confirmed Fraud",
        "Resolved – Legitimate",
    ]
    colors = {
        "New": "#FB7185",
        "Under Review": "#F59E0B",
        "Escalated": "#E11D48",
        "Resolved – Confirmed Fraud": "#10B981",
        "Resolved – Legitimate": "#34D399",
    }
    counts = alerts_df["Alert Status"].value_counts().to_dict() if not alerts_df.empty else {}
    ordered_rev = list(reversed(order))
    x_vals = [int(counts.get(st_name, 0)) for st_name in ordered_rev]

    fig = go.Figure(
        data=[
            go.Bar(
                x=x_vals,
                y=ordered_rev,
                orientation="h",
                marker=dict(color=[colors[s] for s in ordered_rev], line=dict(width=0)),
                text=x_vals,
                textposition="auto",
                textfont=dict(color="#FFFFFF", family="JetBrains Mono, monospace"),
                hovertemplate="<b>%{y}</b><br>Count: %{x:,}<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        **_LAYOUT_BASE,
        height=300,
        xaxis=dict(title="Alerts", gridcolor="rgba(255,255,255,0.06)", zeroline=False),
        yaxis=dict(title="", automargin=True, gridcolor="rgba(255,255,255,0.03)"),
    )
    return fig


def build_volume_over_time_chart(trend_df: pd.DataFrame, axis_label: str) -> go.Figure:
    """Create a dark fintech bar/area trend chart of total transaction volume across periods."""
    fig = go.Figure(
        data=[
            go.Bar(
                x=trend_df["Period"],
                y=trend_df["Total Volume"],
                marker=dict(color="#FB7185", line=dict(width=0)),
                text=trend_df["Total Volume"],
                textposition="auto",
                textfont=dict(color="#FFFFFF", family="JetBrains Mono, monospace"),
                hovertemplate="<b>%{x}</b><br>Total Volume: %{y:,}<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        **_LAYOUT_BASE,
        height=320,
        xaxis=dict(title=axis_label, automargin=True, gridcolor="rgba(255,255,255,0.03)"),
        yaxis=dict(title="Transaction Volume", gridcolor="rgba(255,255,255,0.06)", zeroline=False),
    )
    return fig


def build_fraud_vs_normal_trend_chart(trend_df: pd.DataFrame, axis_label: str) -> go.Figure:
    """Create a grouped bar chart comparing Predicted Fraud vs. Predicted Normal over time."""
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=trend_df["Period"],
            y=trend_df["Predicted Normal"],
            name="Predicted Normal",
            marker=dict(color="#10B981"),
            hovertemplate="<b>%{x}</b><br>Predicted Normal: %{y:,}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            x=trend_df["Period"],
            y=trend_df["Predicted Fraud"],
            name="Predicted Fraud",
            marker=dict(color="#FF5A5F"),
            hovertemplate="<b>%{x}</b><br>Predicted Fraud: %{y:,}<extra></extra>",
        )
    )
    fig.update_layout(
        **_LAYOUT_BASE,
        barmode="group",
        height=320,
        xaxis=dict(title=axis_label, automargin=True, gridcolor="rgba(255,255,255,0.03)"),
        yaxis=dict(title="Transactions", gridcolor="rgba(255,255,255,0.06)", zeroline=False),
        legend=dict(orientation="h", y=1.12, x=0),
    )
    return fig


def build_fraud_rate_trend_chart(trend_df: pd.DataFrame, axis_label: str) -> go.Figure:
    """Create a line chart of Predicted Fraud Rate (%) across sequential periods."""
    fig = go.Figure(
        data=[
            go.Scatter(
                x=trend_df["Period"],
                y=trend_df["Fraud Rate (%)"],
                mode="lines+markers",
                line=dict(color="#FF5A5F", width=2.5),
                marker=dict(color="#E11D48", size=8, line=dict(color="#FFFFFF", width=1)),
                fill="tozeroy",
                fillcolor="rgba(255, 90, 95, 0.14)",
                customdata=trend_df[["Predicted Fraud", "Total Volume"]].to_numpy(),
                hovertemplate=(
                    "<b>%{x}</b><br>"
                    "Predicted Fraud Rate: %{y:.2f}%<br>"
                    "Predicted Fraud: %{customdata[0]:,} / %{customdata[1]:,}<extra></extra>"
                ),
            )
        ]
    )
    fig.update_layout(
        **_LAYOUT_BASE,
        height=320,
        xaxis=dict(title=axis_label, automargin=True, gridcolor="rgba(255,255,255,0.03)"),
        yaxis=dict(
            title="Predicted Fraud Rate (%)",
            rangemode="tozero",
            gridcolor="rgba(255,255,255,0.06)",
            zeroline=False,
        ),
    )
    return fig


def build_amount_trend_chart(trend_df: pd.DataFrame, axis_label: str) -> go.Figure:
    """Create an amount trend chart showing Average Amount across periods (no currency assumed)."""
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=trend_df["Period"],
            y=trend_df["Total Amount"],
            name="Total Amount",
            marker=dict(color="rgba(251, 113, 133, 0.35)"),
            hovertemplate="<b>%{x}</b><br>Total Amount: %{y:,.2f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=trend_df["Period"],
            y=trend_df["Avg Amount"],
            name="Average Amount",
            yaxis="y2",
            mode="lines+markers",
            line=dict(color="#FF5A5F", width=2.5),
            marker=dict(color="#FFFFFF", size=7, line=dict(color="#FF5A5F", width=2)),
            hovertemplate="<b>%{x}</b><br>Avg Amount: %{y:,.2f}<extra></extra>",
        )
    )
    fig.update_layout(
        **_LAYOUT_BASE,
        height=320,
        xaxis=dict(title=axis_label, automargin=True, gridcolor="rgba(255,255,255,0.03)"),
        yaxis=dict(
            title="Total Amount",
            gridcolor="rgba(255,255,255,0.06)",
            zeroline=False,
        ),
        yaxis2=dict(
            title="Average Amount",
            overlaying="y",
            side="right",
            showgrid=False,
            zeroline=False,
        ),
        legend=dict(orientation="h", y=1.12, x=0),
    )
    return fig


def build_risk_category_trend_chart(trend_df: pd.DataFrame, axis_label: str) -> go.Figure:
    """Create a stacked bar chart of 4-tier Risk Category counts over time."""
    palette = [
        ("Low", "#10B981"),
        ("Medium", "#F59E0B"),
        ("High", "#FF5A5F"),
        ("Critical", "#E11D48"),
    ]
    fig = go.Figure()
    for cat, color in palette:
        fig.add_trace(
            go.Bar(
                x=trend_df["Period"],
                y=trend_df[cat],
                name=cat,
                marker=dict(color=color),
                hovertemplate=f"<b>%{{x}}</b><br>{cat} Risk: %{{y:,}}<extra></extra>",
            )
        )
    fig.update_layout(
        **_LAYOUT_BASE,
        barmode="stack",
        height=320,
        xaxis=dict(title=axis_label, automargin=True, gridcolor="rgba(255,255,255,0.03)"),
        yaxis=dict(title="Transactions", gridcolor="rgba(255,255,255,0.06)", zeroline=False),
        legend=dict(orientation="h", y=1.12, x=0),
    )
    return fig


def build_fraud_by_type_chart(type_df: pd.DataFrame) -> go.Figure:
    """Create a chart of Predicted Fraud count and Fraud Rate (%) by Transaction Type."""
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=type_df["Transaction Type"],
            y=type_df["Predicted Fraud"],
            name="Predicted Fraud",
            marker=dict(color="#FF5A5F"),
            customdata=type_df[["Total Volume", "Fraud Rate (%)"]].to_numpy(),
            hovertemplate=(
                "<b>%{x}</b><br>"
                "Predicted Fraud: %{y:,} / %{customdata[0]:,}<br>"
                "Fraud Rate: %{customdata[1]:.2f}%<extra></extra>"
            ),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=type_df["Transaction Type"],
            y=type_df["Fraud Rate (%)"],
            name="Fraud Rate (%)",
            yaxis="y2",
            mode="lines+markers",
            line=dict(color="#FDA4AF", width=2.2),
            marker=dict(color="#E11D48", size=8),
            hovertemplate="<b>%{x}</b><br>Fraud Rate: %{y:.2f}%<extra></extra>",
        )
    )
    fig.update_layout(
        **_LAYOUT_BASE,
        height=320,
        xaxis=dict(title="Transaction Type", automargin=True, gridcolor="rgba(255,255,255,0.03)"),
        yaxis=dict(title="Predicted Fraud Count", gridcolor="rgba(255,255,255,0.06)", zeroline=False),
        yaxis2=dict(
            title="Fraud Rate (%)",
            overlaying="y",
            side="right",
            rangemode="tozero",
            showgrid=False,
            zeroline=False,
        ),
        legend=dict(orientation="h", y=1.12, x=0),
    )
    return fig
