
import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

# Page configuration
st.set_page_config(
    page_title="FraudGuard",
    page_icon="🔍",
    layout="wide"
)

# Load trained model
@st.cache_resource
def load_model():
    return joblib.load("models/fraudguard_model.pkl")

bundle = load_model()

model = bundle["model"]
scaler = bundle["scaler"]
features = bundle["features"]

# Sidebar
st.sidebar.title("FraudGuard")
st.sidebar.caption("Credit Card Fraud Detection")

st.sidebar.divider()

st.sidebar.markdown("### Navigation")
st.sidebar.markdown("🏠 Dashboard")
st.sidebar.markdown("📊 Transaction Analysis")
st.sidebar.markdown("📁 Reports")

st.sidebar.divider()
st.sidebar.caption("Machine Learning Project")

# Main heading
st.title("Fraud Detection Dashboard")
st.write("Monitor and analyze potentially fraudulent transactions.")

st.divider()

# Upload section
st.subheader("Upload Transaction Data")

uploaded_file = st.file_uploader(
    "Choose a CSV file",
    type=["csv"]
)

if uploaded_file is not None:

    try:
        data = pd.read_csv(uploaded_file)

        missing_columns = [
            col for col in features
            if col not in data.columns
        ]

        if missing_columns:
            st.error(
                "Missing columns: "
                + ", ".join(missing_columns)
            )

        else:

            if data.empty:
                st.warning("The uploaded file is empty.")

            elif st.button("Analyze Transactions", type="primary"):

                X = data[features].copy()

                # Validate numeric data
                if not all(
                    pd.api.types.is_numeric_dtype(X[col])
                    for col in features
                ):
                    st.error("All transaction features must be numeric.")

                    # Scale input features
                    X[["Time", "Amount"]] = scaler.transform(
                        X[["Time", "Amount"]]
                    )

                    # Fraud Detection Threshold
                    threshold = 0.3

                    # Predictions
                    probabilities = model.predict_proba(X)[:, 1]

                    predictions = (
                        probabilities >= threshold
                    ).astype(int)

                    # Results dataframe
                    results = data.copy()

                    results.insert(
                        0,
                        "Transaction ID",
                        range(1, len(data) + 1)
                    )

                    results["Prediction"] = [
                        "Fraud" if p == 1 else "Normal"
                        for p in predictions
                    ]

                    results["Fraud Probability (%)"] = (
                        probabilities * 100
                    ).round(2)

                    # Summary
                    total = len(results)
                    fraud = int((predictions == 1).sum())
                    normal = int((predictions == 0).sum())

                    st.session_state["results"] = results

    except Exception as e:
        st.error(f"Unable to analyze file: {e}")



# Display analysis
if "results" in st.session_state:

    results = st.session_state["results"]

    st.divider()
    st.subheader("Analysis Overview")

    total = len(results)
    fraud = int((results["Prediction"] == "Fraud").sum())
    normal = int((results["Prediction"] == "Normal").sum())

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Transactions", total)
    col2.metric("Normal Transactions", normal)
    col3.metric("Fraud Transactions", fraud)

    st.divider()

    # Charts
    st.subheader("Transaction Analytics")

    chart1, chart2 = st.columns(2)

    with chart1:
        st.markdown("**Transaction Distribution**")

        fig, ax = plt.subplots(figsize=(5, 4))

        ax.pie(
            [normal, fraud],
            labels=["Normal", "Fraud"],
            autopct="%1.1f%%",
            startangle=90
        )

        ax.set_title("Normal vs Fraud")
        st.pyplot(fig)
        plt.close(fig)

    with chart2:
        st.markdown("**Fraud Probability Distribution**")

        st.bar_chart(
            results["Fraud Probability (%)"],
            height=300
        )

    st.divider()

    # Transaction filtering
    st.subheader("Transaction Records")

    filter_option = st.selectbox(
        "Filter transactions",
        ["All", "Normal", "Fraud"]
    )

    if filter_option == "Normal":
        filtered = results[
            results["Prediction"] == "Normal"
        ]
    elif filter_option == "Fraud":
        filtered = results[
            results["Prediction"] == "Fraud"
        ]
    else:
        filtered = results.copy()

    search_id = st.text_input("Search Transaction ID")

    if search_id.strip():
        if search_id.isdigit():
            filtered = filtered[
                filtered["Transaction ID"] == int(search_id)
            ]
        else:
            st.warning("Enter a valid numeric transaction ID.")

    display_columns = [
        "Transaction ID",
        "Time",
        "Amount",
        "Prediction",
        "Fraud Probability (%)"
    ]

    st.dataframe(
        filtered[display_columns],
        use_container_width=True,
        hide_index=True
    )

    # Individual Transaction Details
    st.divider()
    st.subheader("Individual Transaction Details")

    selected_id = st.selectbox(
        "Select Transaction ID",
        results["Transaction ID"].tolist(),
        key="selected_transaction"
    )

    selected_transaction = results[
        results["Transaction ID"] == selected_id
    ].iloc[0]

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Transaction Amount",
        f"${selected_transaction['Amount']:.2f}"
    )

    col2.metric(
        "Prediction",
        selected_transaction["Prediction"]
    )

    col3.metric(
        "Fraud Score",
        f"{selected_transaction['Fraud Probability (%)']:.2f}%"
    )

    if selected_transaction["Prediction"] == "Fraud":
        st.error("Potentially suspicious transaction detected!")
    else:
        st.success("Transaction classified as normal.")

    with st.expander("View Complete Transaction Details"):
        st.write(selected_transaction[features])

    # Download report
    st.divider()

    csv = results.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="Download Full Report",
        data=csv,
        file_name="FraudGuard_Report.csv",
        mime="text/csv"
    )

else:
    st.info(
        "Upload a transaction CSV file and click "
        "'Analyze Transactions' to view the report."
    )
