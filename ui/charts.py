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
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=results["Transaction ID"],
            y=results["Fraud Probability (%)"],
            marker=dict(color=colors, line=dict(width=0)),
            customdata=results[["Prediction", "Risk Level", "Amount"]].to_numpy(),
            hovertemplate=(
                "<b>Tx #%{x}</b><br>"
                "Probability: %{y:.2f}%<br>"
                "Prediction: %{customdata[0]}<br>"
                "Risk: %{customdata[1]}<br>"
                "Amount: %{customdata[2]:.2f}<extra></extra>"
            ),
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
    """Create a horizontal bar chart of top Random Forest feature importances."""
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
