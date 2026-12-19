import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

    
from dashboard.api_client import (
    predict_batch_customers
)
from datetime import date

from dashboard.data_loader import load_customers

from src.feature_engineering import (
    generate_customer_features
)

BASE_DIR = Path(__file__).resolve().parent.parent

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import requests

from dashboard.api_client import (
    check_health,
    predict_customer,
    get_model_information
)

from dashboard.data_loader import (
    load_profiles,
    load_segments,
    load_shap_importance,
    load_report,
    REPORT_DIR
)


st.set_page_config(
    page_title="E-Commerce Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)


COLORS = {
    "High-Value Inactive Customers": "#2563EB",
    "Low-Value Inactive Customers": "#64748B",
    "Recent Customers": "#16A34A",
    "Repeat Customers": "#D97706"
}

def sidebar():

    st.sidebar.title("E-Commerce AI")

    st.sidebar.caption(
        "Customer Intelligence Platform"
    )

    st.sidebar.divider()

    page = st.sidebar.radio(
        "Navigation",
        [
            "Business Overview",
            "Customer Prediction",
            "Customer Segmentation",
            "Model Explainability",
            "Batch Prediction"
        ]
    )

    st.sidebar.divider()

    if check_health():

        st.sidebar.success("API Connected")

    else:

        st.sidebar.error("API Disconnected")

    st.sidebar.caption("Version 1.0.0")

    st.sidebar.caption(
        "Historical data: Olist E-Commerce"
    )

    return page


def display_prediction(result):

    purchase = result["purchase"]
    spending = result["spending"]
    segment = result["segmentation"]

    st.divider()

    st.subheader("Customer Intelligence Results")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Repeat Purchase Probability",
        f'{purchase["purchase_probability"] * 100:.2f}%'
    )

    c2.metric(
        "Expected 90-Day Spending",
        f'R${spending["expected_spending"]:,.2f}'
    )

    c3.metric(
        "Customer Cluster",
        segment["cluster"]
    )

    st.success(segment["segment"])

    st.write(
        "**Purchase Prediction:**",
        "Repeat purchase predicted"
        if purchase["prediction"] == 1
        else "No repeat purchase predicted"
    )

    st.caption(
        f'Classification model: {purchase["model"]}'
    )

    st.caption(
        f'Spending model: {spending["model"]}'
    )

    st.warning(
        "Purchase probabilities are not verified as "
        "calibrated. Spending estimates are experimental."
    )

    with st.expander("View API Response"):
        st.json(result)


def overview_page():

    st.title("Business Overview")

    st.caption(
        "Historical customer analytics — May 2018 snapshot"
    )

    profiles = load_profiles()

    total_customers = profiles["Customers"].sum()

    total_spending = profiles["Total_Monetary"].sum()

    total_segments = len(profiles)

    avg_spending = total_spending / total_customers

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Total Customers",
        f"{total_customers:,.0f}"
    )

    c2.metric(
        "Historical Spending",
        f"R${total_spending / 1e6:.2f}M"
    )

    c3.metric(
        "Customer Segments",
        total_segments
    )

    c4.metric(
        "Avg. Customer Spending",
        f"R${avg_spending:,.2f}"
    )

    st.divider()

    left, right = st.columns(2)

    with left:

        fig = px.pie(
            profiles,
            names="Segment",
            values="Customers",
            hole=0.5,
            color="Segment",
            color_discrete_map=COLORS,
            title="Customer Distribution"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with right:

        fig = px.bar(
            profiles,
            x="Total_Monetary",
            y="Segment",
            orientation="h",
            color="Segment",
            color_discrete_map=COLORS,
            title="Historical Spending by Segment"
        )

        fig.update_layout(showlegend=False)

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.subheader("Business Insights")

    top_segment = profiles.loc[
        profiles["Total_Monetary"].idxmax()
    ]

    spending_share = (
        top_segment["Total_Monetary"] /
        total_spending * 100
    )

    st.info(
        f'{top_segment["Segment"]} contributed '
        f'{spending_share:.2f}% of historical spending.'
    )

    st.caption(
        "Historical spending is descriptive, "
        "not a forecast of future revenue."
    )


def custom_customer_input():

    st.subheader("Customer Order History")

    st.caption(
        "Enter completed historical orders. "
        "All ML features will be calculated automatically."
    )

    cutoff_date = st.date_input(
        "Prediction Date",
        value=date(2018, 5, 1)
    )

    default_orders = pd.DataFrame({
        "order_date": [
            date(2018, 1, 10),
            date(2018, 2, 15),
            date(2018, 4, 1)
        ],

        "amount": [200.0, 300.0, 400.0],

        "products": [2, 3, 1],

        "freight": [20.0, 30.0, 15.0],

        "delivery_days": [8.0, 10.0, 12.0],

        "delivery_delay": [-2.0, 1.0, 0.0],

        "installments": [2, 3, 4]
    })

    edited_orders = st.data_editor(
        default_orders,

        num_rows="dynamic",

        hide_index=True,

        use_container_width=True,

        key="custom_orders",

        column_config={

            "order_date": st.column_config.DateColumn(
                "Order Date",
                required=True
            ),

            "amount": st.column_config.NumberColumn(
                "Total Payment (BRL)",
                min_value=0.0,
                format="%.2f",
                required=True
            ),

            "products": st.column_config.NumberColumn(
                "Products",
                min_value=1,
                step=1,
                required=True
            ),

            "freight": st.column_config.NumberColumn(
                "Freight",
                min_value=0.0,
                required=True
            ),

            "delivery_days": st.column_config.NumberColumn(
                "Delivery Days",
                min_value=0.0,
                required=True
            ),

            "delivery_delay": st.column_config.NumberColumn(
                "Delivery Delay",
                required=True
            ),

            "installments": st.column_config.NumberColumn(
                "Installments",
                min_value=0,
                step=1,
                required=True
            )
        }
    )

    if st.button(
        "Generate Prediction",
        type="primary"
    ):

        return generate_customer_features(
            edited_orders,
            cutoff_date
        )

    return None


def existing_customer_input():

    customers = load_customers()

    customer_id = st.selectbox(
        "Search Customer ID",
        customers["customer_unique_id"].unique(),
        index=None,
        placeholder="Select customer"
    )

    if customer_id is None:
        return None

    customer = customers.loc[
        customers["customer_unique_id"] == customer_id
    ].iloc[0]

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Recency",
        f'{customer["recency"]:.0f} days'
    )

    c2.metric(
        "Total Orders",
        int(customer["frequency"])
    )

    c3.metric(
        "Historical Spending",
        f'R${customer["monetary"]:,.2f}'
    )

    if not st.button(
        "Generate Prediction",
        type="primary"
    ):
        return None

    model_info = get_model_information()

    features = list(dict.fromkeys(
        model_info["classification"]["features"]
        + model_info["regression"]["features"]
        + model_info["segmentation"]["features"]
    ))

    return {
        feature: (
            None if pd.isna(customer[feature])
            else float(customer[feature])
        )
        for feature in features
    }


def prediction_page():

    st.title("Customer Prediction")

    mode = st.radio(
        "Select Prediction Mode",
        [
            "Existing Customer",
            "Custom Customer"
        ],
        horizontal=True
    )

    try:

        if mode == "Existing Customer":

            st.caption(
                "Historical snapshot: May 2018"
            )

            payload = existing_customer_input()

        else:

            payload = custom_customer_input()

        if payload is not None:

            with st.expander(
                "Automatically Generated Features"
            ):

                st.json(payload)

            with st.spinner("Analyzing customer..."):

                result = predict_customer(payload)

            display_prediction(result)

    except (
        ValueError,
        TypeError,
        KeyError,
        requests.RequestException
    ) as error:

        st.error(f"Prediction failed: {error}")


def segmentation_page():

    st.title("Customer Segmentation")

    st.caption(
        "RFM analysis and K-Means customer clustering"
    )

    profiles = load_profiles()

    segments = load_segments()

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Algorithm",
        "K-Means"
    )

    c2.metric(
        "Number of Clusters",
        len(profiles)
    )

    metrics = load_report(
        "final_clustering_metrics.csv"
    )

    c3.metric(
        "Silhouette Score",
        f'{metrics["Silhouette"].iloc[0]:.4f}'
    )

    st.divider()

    st.subheader("PCA Cluster Visualization")

    fig = px.scatter(
        segments,
        x="PC1",
        y="PC2",
        color="Segment",
        color_discrete_map=COLORS,
        opacity=0.65,
        render_mode="webgl",
        title="Customer Segments in PCA Space"
    )

    fig.update_traces(
        marker={"size": 5}
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.caption(
        "Visualization uses up to 5,000 sampled customers. "
        "Clustering was performed using all five features."
    )

    st.subheader("Customer Segment Profiles")

    st.dataframe(
        profiles,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("RFM Behaviour Comparison")

    metrics = {
        "Average Recency": "Avg_Recency",
        "Average Frequency": "Avg_Frequency",
        "Average Monetary": "Avg_Monetary"
    }

    selected_metric = st.selectbox(
        "Select comparison metric",
        list(metrics.keys())
    )

    fig = px.bar(
        profiles,
        x="Segment",
        y=metrics[selected_metric],
        color="Segment",
        color_discrete_map=COLORS,
        title=selected_metric
    )

    fig.update_layout(showlegend=False)

    st.plotly_chart(
        fig,
        use_container_width=True
    )


    st.subheader("Recommended Business Strategies")

    strategies = {
        "High-Value Inactive Customers":
            "Personalized re-engagement campaigns.",

        "Low-Value Inactive Customers":
            "Low-cost promotions and discount offers.",

        "Recent Customers":
            "Product recommendations and second-order offers.",

        "Repeat Customers":
            "Loyalty rewards and personalized offers."
    }

    for segment, strategy in strategies.items():

        with st.expander(segment):

            st.write(strategy)

    st.caption(
        "These are proposed marketing strategies, "
        "not experimentally validated campaign outcomes."
    )


def explainability_page():

    st.title("Model Explainability")

    st.caption(
        "Understand model behaviour and predictive limitations."
    )

    shap_df = load_shap_importance()

    st.subheader("SHAP Feature Importance")

    top_features = (
        shap_df.nlargest(10, "Importance")
        .sort_values("Importance")
    )

    fig = px.bar(
        top_features,
        x="Importance",
        y="Feature",
        orientation="h",
        color="Importance",
        color_continuous_scale="Blues",
        title="Top 10 Important Features"
    )

    fig.update_layout(
        coloraxis_showscale=False
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.caption(
        "Mean absolute SHAP contributions in log-odds. "
        "Importance does not imply causation."
    )

    shap_image = REPORT_DIR / "shap_beeswarm.png"

    if shap_image.exists():

        st.subheader("SHAP Beeswarm Plot")

        st.image(
            str(shap_image),
            use_container_width=True
        )

    st.divider()

    st.subheader("Classification Performance")

    c1, c2, c3 = st.columns(3)

    c1.metric("Test Lift@10%", "2.00x")

    c2.metric("Test Average Precision", "0.0132")

    c3.metric("Test Recall", "3.29%")

    st.info(
        "The top 10% of ranked customers captured "
        "20% of actual repeat purchasers in the test data."
    )

    st.subheader("Regression — Original Baseline Test Results")

    st.subheader("Dynamic Spending — Validation Results")

    dynamic_comparison = load_report(
    "dynamic_spending_comparison.csv"
    )

    st.dataframe(
    dynamic_comparison.round(4),
    hide_index=True,
    use_container_width=True
    )

    st.warning(
    "Two-Part Mean is an experimental dynamic model. "
    "It has not demonstrated better validation RMSE "
    "than the original baseline."
    )

    regression = load_report(
        "regression_test_results.csv"
    ).iloc[0]

    c4, c5, c6 = st.columns(3)

    c4.metric(
        "Test RMSE",
        f'{regression["RMSE"]:.4f}'
    )

    c5.metric(
        "Test MAE",
        f'{regression["MAE"]:.4f}'
    )

    c6.metric(
        "Test R²",
        f'{regression["R2"]:.4f}'
    )

    revenue = pd.DataFrame({
        "Type": ["Actual", "Predicted"],

        "Spending": [
            regression["Actual_Revenue"],
            regression["Predicted_Revenue"]
        ]
    })

    fig = px.bar(
        revenue,
        x="Type",
        y="Spending",
        color="Type",
        text_auto=".2f",
        title="Actual vs Predicted Test Spending"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.warning(
        "Dummy Mean achieved the lowest validation RMSE, "
        "but it is not a reliable customer-level "
        "revenue forecasting model."
    )

    with st.expander("Model Information"):

        try:

            st.json(get_model_information())

        except (requests.RequestException, ValueError):

            st.error("Model information API unavailable.")


def batch_prediction_page():

    st.title("Batch Customer Intelligence")

    st.caption(
        "Analyze historical customers and identify "
        "potential repeat purchasers."
    )

    if st.button(
        "Analyze All Customers",
        type="primary"
    ):

        try:

            with st.spinner(
                "Generating customer predictions..."
            ):

                st.session_state["batch_results"] = (
                    predict_batch_customers()
                )

        except (
            requests.RequestException,
            ValueError
        ) as error:

            st.error(str(error))
            return

    if "batch_results" not in st.session_state:

        st.info(
            "Click Analyze All Customers to begin."
        )

        return

    results = st.session_state["batch_results"]

    # Business KPIs

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Total Customers",
        f"{len(results):,}"
    )

    c2.metric(
        "Predicted Repeat Buyers",
        f'{results["purchase_prediction"].sum():,}'
    )

    c3.metric(
        "Estimated Future Spending",
        f'R${results["expected_spending"].sum():,.2f}'
    )

    c4.metric(
        "Customer Segments",
        results["segment"].nunique()
    )

    st.warning(
        "Spending estimates are experimental and "
        "purchase probabilities are not verified "
        "as calibrated."
    )

    st.divider()

    # Filters

    st.subheader("Customer Targeting")

    top_percent = st.slider(
        "Top Customers by Purchase Probability (%)",
        min_value=1,
        max_value=100,
        value=10
    )

    segments = st.multiselect(
        "Filter Customer Segments",
        options=sorted(
            results["segment"].dropna().unique()
        )
    )

    selected_count = max(
        1,
        int(np.ceil(
            len(results) * top_percent / 100
        ))
    )

    filtered = results.head(
        selected_count
    ).copy()

    if segments:

        filtered = filtered[
            filtered["segment"].isin(segments)
        ]

    st.write(
        f"Selected customers: {len(filtered):,}"
    )

    # Customer segment distribution

    segment_counts = (
        filtered["segment"]
        .value_counts()
        .rename_axis("Segment")
        .reset_index(name="Customers")
    )

    fig = px.bar(
        segment_counts,
        x="Segment",
        y="Customers",
        color="Segment",
        title="Selected Customer Distribution"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # Customer prediction table

    st.subheader("Customer Prediction Report")

    display_df = filtered.copy()

    display_df["purchase_probability"] *= 100

    st.dataframe(
        display_df,
        hide_index=True,
        use_container_width=True,
        column_config={

            "purchase_probability":
                st.column_config.ProgressColumn(
                    "Purchase Probability (%)",
                    min_value=0,
                    max_value=100,
                    format="%.2f%%"
                ),

            "expected_spending":
                st.column_config.NumberColumn(
                    "Expected Spending (BRL)",
                    format="%.2f"
                )
        }
    )

    # Download report

    st.download_button(
        label="Download Customer Report",
        data=filtered.to_csv(index=False),
        file_name="customer_predictions.csv",
        mime="text/csv"
    )


def main():

    page = sidebar()

    pages = {
        "Business Overview": overview_page,

        "Customer Prediction": prediction_page,

        "Customer Segmentation": segmentation_page,

        "Model Explainability": explainability_page,

        "Batch Prediction": batch_prediction_page,
    }

    try:

        pages[page]()

    except FileNotFoundError as error:

        st.error(
            f"Required project data is missing: {error}"
        )

    except KeyError as error:

        st.error(
            f"Required report column is missing: {error}"
        )


if __name__ == "__main__":

    main()