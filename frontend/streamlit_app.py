import tempfile
import os
import requests
import pandas as pd
import time
import streamlit as st
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
)
BATCH_PREDICTION_ENABLED = (
    os.getenv("BATCH_PREDICTION_ENABLED", "true").lower() == "true"
)

st.set_page_config(
    page_title="Customer Churn Analytics",
    page_icon="📊",
    layout="wide"
)

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")

# ---------------- Styling ---------------- #

st.markdown("""
<style>
.owner-watermark {
    position: fixed;
    bottom: 15px;
    right: 15px;
    background: rgba(240, 242, 246, 0.9);
    color: #31333F;
    padding: 6px 12px;
    border-radius: 4px;
    font-size: 12px;
    font-weight: 600;
    border: 1px solid #d3d3d3;
    z-index: 999999;
    pointer-events: none;
}
@media (prefers-color-scheme: dark) {
    .owner-watermark {
        background: rgba(14, 17, 23, 0.9);
        color: #FAFAFA;
        border: 1px solid #4a4a4a;
    }
}
</style>
<div class="owner-watermark">
    Developed by: <b>Akash Kadam 🚀</b>
</div>
""", unsafe_allow_html=True)

st.title("Customer Churn Prediction & Analytics")
st.caption("Batch predictions | Real-time Kafka streaming")

# ---------------- Navigation ---------------- #

tab_stream, tab_batch, tab_drivers = st.tabs([
    "⚡ Real-Time Prediction",
    "📁 Batch CSV Prediction",
    "📊 Churn Driver Analysis"
])

# ============================================================
# BATCH CSV PREDICTION
# ============================================================

with tab_batch:
    if not BATCH_PREDICTION_ENABLED:
        st.warning(
            "⚠️ Batch Prediction Temporarily Unavailable"
        )

        st.info(
            "Batch CSV prediction is temporarily unavailable due to "
            "memory constraints on our current hosting environment. "
            "We are working to restore this service. Please try again later."
        )

        st.success(
            "Real-Time Prediction is still available."
        )

    else:
        st.subheader("Batch Customer Prediction")
        st.write("Upload a customer CSV file to generate churn predictions.")
        # Downloadable demo dataset
        sample_csv_path = os.path.join(
            os.path.dirname(__file__),
            "sample_customer_churn.csv"
        )

        with open(sample_csv_path, "rb") as sample_file:
            sample_csv_data = sample_file.read()

        st.download_button(
            label="📥 Download Sample CSV",
            data=sample_csv_data,
            file_name="sample_customer_churn.csv",
            mime="text/csv",
            help="Download a sample dataset to test batch predictions."
        )
        st.info(
        "Don't have your own customer dataset? Download this sample CSV "
        "to try batch predictions. You can edit the file, change customer "
        "details, or add more records, then upload it again to explore "
        "different prediction and analysis results. Keep the column names "
        "and accepted values unchanged."
        )

        st.caption(
            "The sample contains 20 synthetic customer records. "
            "You can inspect the CSV before uploading it."
        )
        uploaded_file = st.file_uploader(
            "Upload CSV",
            type=["csv"],
            key="batch_csv"
        )

        if uploaded_file is not None:
            try:
                uploaded_file.seek(0)
                preview_df = pd.read_csv(uploaded_file, nrows=10)

                st.write("### Dataset Preview")
                st.dataframe(preview_df.head(10), use_container_width=True)

                st.caption(
                    f"Showing first 10 rows | "
                    f"Columns: {len(preview_df.columns)}"
                )

                if st.button("Run Batch Prediction", type="primary"):
                    uploaded_file.seek(0)

                    with st.spinner("Processing batch predictions..."):
                        response = requests.post(
                            f"{API_BASE_URL}/predict/batch",
                            files={
                                "file": (
                                    uploaded_file.name,
                                    uploaded_file,
                                    "text/csv"
                                )
                            },
                            timeout=300
                        )

                    if response.ok:
                        result = response.json()

                        st.session_state["batch_result"] = result
                        st.session_state["batch_filename"] = uploaded_file.name

                        # Retrieve individual customer predictions
                        details_response = requests.get(
                            f"{API_BASE_URL}/batches/{result['batch_id']}/results",
                            timeout=60
                        )

                        if details_response.ok:
                            details = details_response.json()
                            st.session_state["batch_predictions"] = details["results"]
                            st.success("Batch prediction completed successfully.")
                        else:
                            st.session_state.pop("batch_predictions", None)
                            st.error(
                                f"Could not retrieve individual predictions: "
                                f"{details_response.status_code} - {details_response.text}"
                            )

                    else:
                        st.error(
                            f"API Error ({response.status_code}): "
                            f"{response.text}"
                        )

            except pd.errors.EmptyDataError:
                st.error("The uploaded CSV file is empty.")
            except pd.errors.ParserError:
                st.error("Unable to parse the CSV file.")
            except requests.RequestException as e:
                st.error(f"API connection error: {e}")
            except Exception as e:
                st.error(f"Error: {e}")

        # Display latest batch result
        if "batch_result" in st.session_state:
            result = st.session_state["batch_result"]

            st.divider()
            st.subheader("Batch Prediction Summary")

            col1, col2, col3, col4 = st.columns(4)

            col1.metric("Total Records", result.get("total_records", 0))
            col2.metric("Processed", result.get("processed_records", 0))
            col3.metric("Predicted Churn", result.get("predicted_churn", 0))
            col4.metric("Failed", result.get("failed_records", 0))

            st.write("**Batch ID:**", result.get("batch_id", "N/A"))
            st.write("**Status:**", result.get("status", "N/A"))

            st.info(
                "Predicted churn represents model predictions, "
                "not necessarily actual customer churn."
            )

            # Show result fields returned by API
            st.write("### API Response")
            st.json(result)

            # Display and download individual predictions
            if "batch_predictions" in st.session_state:
                predictions = st.session_state["batch_predictions"]

                if predictions:
                    result_df = pd.DataFrame(predictions)

                    st.divider()
                    st.subheader("Individual Customer Predictions")

                    st.caption(f"Showing {len(result_df):,} customer predictions")

                    st.dataframe(
                        result_df,
                        use_container_width=True,
                        hide_index=True
                    )

                    csv_data = result_df.to_csv(index=False).encode("utf-8")

                    st.download_button(
                        label="Download Predictions CSV",
                        data=csv_data,
                        file_name="customer_churn_predictions.csv",
                        mime="text/csv",
                        key="download_batch_predictions"
                    )

                    # Business-focused churn insights
                    st.divider()
                    st.subheader("Business Insights")

                    # Actual vs Predicted Churn Rate
                    if "actual_churn" in result_df.columns:

                        labeled_df = result_df.dropna(
                            subset=["actual_churn"]
                        ).copy()

                        labeled_df["actual_churn"] = (
                            labeled_df["actual_churn"].astype(str).str.strip()
                        )

                        labeled_df["predicted_churn"] = (
                            labeled_df["predicted_churn"].astype(str).str.strip()
                        )

                        labeled_df = labeled_df[
                            labeled_df["actual_churn"].isin(["Yes", "No"])
                            & labeled_df["predicted_churn"].isin(["Yes", "No"])
                        ]

                        if not labeled_df.empty:

                            actual_rate = (
                                labeled_df["actual_churn"].eq("Yes").mean() * 100
                            )

                            predicted_rate = (
                                labeled_df["predicted_churn"].eq("Yes").mean() * 100
                            )

                            col1, col2, col3 = st.columns(3)

                            col1.metric(
                                "Actual Churn Rate",
                                f"{actual_rate:.2f}%"
                            )

                            col2.metric(
                                "Predicted Churn Rate",
                                f"{predicted_rate:.2f}%"
                            )

                            col3.metric(
                                "Rate Difference",
                                f"{abs(actual_rate - predicted_rate):.2f} percentage points"
                            )

                            comparison_df = pd.DataFrame({
                                "Churn Rate": [
                                    actual_rate,
                                    predicted_rate
                                ]
                            }, index=["Actual", "Predicted"])

                            st.write("### Actual vs Predicted Churn")

                            st.bar_chart(comparison_df)

                        else:
                            st.info("No valid actual labels available for comparison.")

                    # Customer Risk Segmentation
                    st.write("### Customer Churn Risk Segmentation")

                    risk_df = result_df.copy()

                    risk_df["churn_probability"] = pd.to_numeric(
                        risk_df["churn_probability"],
                        errors="coerce"
                    )

                    risk_df = risk_df.dropna(subset=["churn_probability"])

                    if not risk_df.empty:

                        risk_df["risk_segment"] = pd.cut(
                            risk_df["churn_probability"],
                            bins=[-0.01, 30, 60, 100],
                            labels=["Low Risk", "Medium Risk", "High Risk"]
                        )

                        risk_counts = (
                            risk_df["risk_segment"]
                            .value_counts()
                            .reindex(
                                ["Low Risk", "Medium Risk", "High Risk"],
                                fill_value=0
                            )
                        )

                        risk_summary = pd.DataFrame({
                            "Customers": risk_counts,
                            "Percentage": (
                                risk_counts / len(risk_df) * 100
                            ).round(2)
                        })

                        col1, col2, col3 = st.columns(3)

                        col1.metric("Low Risk", int(risk_counts["Low Risk"]))
                        col2.metric("Medium Risk", int(risk_counts["Medium Risk"]))
                        col3.metric("High Risk", int(risk_counts["High Risk"]))

                        st.bar_chart(risk_summary[["Customers"]])

                        st.write("### Risk Segment Distribution")

                        st.dataframe(
                            risk_summary,
                            use_container_width=True
                        )

                        st.caption(
                            "Risk thresholds: Low < 30%, Medium 30–60%, "
                            "High > 60%. These are initial analytical segments, "
                            "not calibrated business intervention thresholds."
                        )

                    else:
                        st.info("No valid churn probabilities available.")


                    # Customer-level prediction error analysis
                    st.divider()
                    st.subheader("Customer-Level Error Analysis")

                    error_df = result_df.copy()

                    if "actual_churn" in error_df.columns:

                        error_df["actual_churn"] = (
                            error_df["actual_churn"].astype(str).str.strip()
                        )

                        error_df["predicted_churn"] = (
                            error_df["predicted_churn"].astype(str).str.strip()
                        )

                        error_df = error_df[
                            error_df["actual_churn"].isin(["Yes", "No"])
                            & error_df["predicted_churn"].isin(["Yes", "No"])
                        ].copy()

                        if not error_df.empty:

                            # False Negatives: Actual churners predicted as No
                            false_negatives = error_df[
                                (error_df["actual_churn"] == "Yes")
                                & (error_df["predicted_churn"] == "No")
                            ].copy()

                            # False Positives: Actual non-churners predicted as Yes
                            false_positives = error_df[
                                (error_df["actual_churn"] == "No")
                                & (error_df["predicted_churn"] == "Yes")
                            ].copy()

                            actual_churners = (
                                error_df["actual_churn"] == "Yes"
                            ).sum()

                            missed_churn_rate = (
                                len(false_negatives) / actual_churners * 100
                                if actual_churners else 0
                            )

                            col1, col2, col3 = st.columns(3)

                            col1.metric(
                                "False Negatives",
                                f"{len(false_negatives):,}"
                            )

                            col2.metric(
                                "False Positives",
                                f"{len(false_positives):,}"
                            )

                            col3.metric(
                                "Missed Churn Rate",
                                f"{missed_churn_rate:.2f}%"
                            )

                            st.caption(
                                f"Actual churners evaluated: {actual_churners:,} | "
                                f"Total evaluated customers: {len(error_df):,}"
                            )

                            # False Negative customers
                            st.write("### False Negative Customers")
                            st.warning(
                                "These customers actually churned but the model "
                                "predicted they would stay."
                            )

                            if not false_negatives.empty:

                                st.dataframe(
                                    false_negatives,
                                    use_container_width=True,
                                    hide_index=True
                                )

                                fn_csv = false_negatives.to_csv(
                                    index=False
                                ).encode("utf-8")

                                st.download_button(
                                    "Download False Negative Customers",
                                    data=fn_csv,
                                    file_name="false_negative_customers.csv",
                                    mime="text/csv",
                                    key="download_false_negatives"
                                )

                            else:
                                st.success("No false negative customers found.")

                            # False Positive customers
                            st.write("### False Positive Customers")
                            st.info(
                                "These customers were predicted to churn but "
                                "actually stayed."
                            )

                            if not false_positives.empty:

                                st.dataframe(
                                    false_positives,
                                    use_container_width=True,
                                    hide_index=True
                                )

                                fp_csv = false_positives.to_csv(
                                    index=False
                                ).encode("utf-8")

                                st.download_button(
                                    "Download False Positive Customers",
                                    data=fp_csv,
                                    file_name="false_positive_customers.csv",
                                    mime="text/csv",
                                    key="download_false_positives"
                                )

                            else:
                                st.success("No false positive customers found.")

                        else:
                            st.info(
                                "No valid actual labels available for error analysis."
                            )

                    else:
                        st.info(
                            "Actual churn labels are unavailable. "
                            "Customer-level error analysis cannot be performed."
                        )



                    # Batch-level model performance analytics
                    st.divider()
                    st.subheader("Batch Model Performance")

                    if "actual_churn" in result_df.columns:

                        evaluation_df = result_df.dropna(
                            subset=["actual_churn"]
                        ).copy()

                        evaluation_df["actual_churn"] = (
                            evaluation_df["actual_churn"].astype(str).str.strip()
                        )

                        evaluation_df["predicted_churn"] = (
                            evaluation_df["predicted_churn"].astype(str).str.strip()
                        )

                        evaluation_df = evaluation_df[
                            evaluation_df["actual_churn"].isin(["Yes", "No"])
                            & evaluation_df["predicted_churn"].isin(["Yes", "No"])
                        ]

                        if not evaluation_df.empty:

                            y_true = evaluation_df["actual_churn"]
                            y_pred = evaluation_df["predicted_churn"]

                            accuracy = accuracy_score(y_true, y_pred)
                            precision = precision_score(
                                y_true, y_pred, pos_label="Yes", zero_division=0
                            )
                            recall = recall_score(
                                y_true, y_pred, pos_label="Yes", zero_division=0
                            )
                            f1 = f1_score(
                                y_true, y_pred, pos_label="Yes", zero_division=0
                            )

                            tn, fp, fn, tp = confusion_matrix(
                                y_true, y_pred, labels=["No", "Yes"]
                            ).ravel()

                            specificity = tn / (tn + fp) if (tn + fp) else 0

                            col1, col2, col3 = st.columns(3)
                            col1.metric("Accuracy", f"{accuracy:.2%}")
                            col2.metric("Precision", f"{precision:.2%}")
                            col3.metric("Recall", f"{recall:.2%}")

                            col4, col5, col6 = st.columns(3)
                            col4.metric("F1-Score", f"{f1:.2%}")
                            col5.metric("Specificity", f"{specificity:.2%}")
                            col6.metric(
                                "Evaluated Records",
                                f"{len(evaluation_df):,}"
                            )

                            # Confusion Matrix
                            st.write("### Confusion Matrix")

                            cm_df = pd.DataFrame(
                                [[tn, fp], [fn, tp]],
                                index=["Actual No", "Actual Yes"],
                                columns=["Predicted No", "Predicted Yes"]
                            )

                            st.dataframe(cm_df, use_container_width=True)

                            st.caption(
                                f"True Negatives: {tn} | False Positives: {fp} | "
                                f"False Negatives: {fn} | True Positives: {tp}"
                            )

                            # ROC-AUC
                            if (
                                y_true.nunique() == 2
                                and "churn_probability" in evaluation_df.columns
                            ):
                                probabilities = (
                                    pd.to_numeric(
                                        evaluation_df["churn_probability"],
                                        errors="coerce"
                                    ) / 100
                                )

                                valid = probabilities.notna()

                                if valid.sum() > 0:
                                    auc = roc_auc_score(
                                        y_true[valid].map({"No": 0, "Yes": 1}),
                                        probabilities[valid]
                                    )
                                    st.metric("ROC-AUC", f"{auc:.4f}")

                            # Classification Report
                            st.write("### Classification Report")

                            report = classification_report(
                                y_true,
                                y_pred,
                                labels=["No", "Yes"],
                                target_names=["No Churn", "Churn"],
                                output_dict=True,
                                zero_division=0
                            )

                            report_df = pd.DataFrame(report).transpose()

                            st.dataframe(
                                report_df.round(4),
                                use_container_width=True
                            )

                        else:
                            st.info("No valid actual labels available for evaluation.")

                    else:
                        st.info(
                            "This batch has no actual churn labels. "
                            "Model performance metrics cannot be calculated."
                        )


                    # ============================================================
        # BATCH HISTORY & HISTORICAL ANALYTICS
        # ============================================================

        st.divider()
        st.header("Batch History & Historical Analytics")

        try:
            history_response = requests.get(
                f"{API_BASE_URL}/batches",
                timeout=30
            )

            if history_response.ok:

                history = history_response.json().get("batches", [])

                if history:

                    history_df = pd.DataFrame(history)

                    st.subheader("Batch History")

                    st.caption(
                        f"Total historical batches: {len(history_df)}"
                    )

                    st.dataframe(
                        history_df[
                            [
                                "filename",
                                "total_records",
                                "processed_records",
                                "failed_records",
                                "status",
                                "created_at"
                            ]
                        ],
                        use_container_width=True,
                        hide_index=True
                    )

                    # Select batches for comparison
                    batch_options = {}

                    for batch in history:
                        batch_id = batch["batch_id"]
                        label = (
                            f"{batch['filename']} "
                            f"[{batch_id[:8]}]"
                        )
                        batch_options[label] = batch

                    labels = list(batch_options.keys())

                    selected_labels = st.multiselect(
                        "Select batches to compare",
                        options=labels,
                        default=labels[:min(5, len(labels))],
                        key="historical_batch_selection"
                    )


                    comparison_rows = []
                    trend_rows = []
                    batch_frames = {}

                    for label in selected_labels:

                        batch = batch_options[label]
                        batch_id = batch["batch_id"]

                        analytics_response = requests.get(
                            f"{API_BASE_URL}/batches/{batch_id}/analytics",
                            timeout=60
                        )

                        if not analytics_response.ok:
                            st.warning(
                                f"Could not retrieve analytics for {label}: "
                                f"{analytics_response.status_code}"
                            )
                            continue

                        analytics = analytics_response.json()

                        if analytics.get("status") != "success":
                            st.warning(f"Invalid analytics response for {label}")
                            continue

                        metrics = analytics.get("metrics", {})

                        comparison_rows.append({
                            "Batch": label,
                            "Records": analytics.get("total_records", 0),
                            "Evaluated Records": analytics.get("evaluated_records", 0),
                            "Accuracy": metrics.get("Accuracy"),
                            "Precision": metrics.get("Precision"),
                            "Recall": metrics.get("Recall"),
                            "F1-Score": metrics.get("F1-Score"),
                            "Specificity": metrics.get("Specificity"),
                            "ROC-AUC": metrics.get("ROC-AUC"),
                        })

                        trend_rows.append({
                            "Batch": label,
                            "Batch Date": batch["created_at"],
                            "Actual Churn Rate": analytics.get("actual_churn_rate"),
                            "Predicted Churn Rate": analytics.get("predicted_churn_rate"),
                        })


                    # Batch comparison
                    if comparison_rows:

                        st.divider()
                        st.subheader("Batch Performance Comparison")

                        comparison_df = pd.DataFrame(comparison_rows)

                        st.dataframe(
                            comparison_df.round(4),
                            use_container_width=True,
                            hide_index=True
                        )

                        st.caption(
                            "Performance metrics are calculated only for "
                            "records with valid actual churn labels."
                        )

                        # Performance trends
                        trend_df = pd.DataFrame(trend_rows)

                        trend_df["Batch Date"] = pd.to_datetime(
                            trend_df["Batch Date"],
                            errors="coerce",
                            utc=True
                        )

                        trend_df = trend_df.dropna(
                            subset=["Batch Date"]
                        ).sort_values("Batch Date")

                        st.divider()
                        st.subheader("Historical Churn Trends")

                        if not trend_df.empty:

                            st.write("Actual vs Predicted Churn Rate")

                            st.line_chart(
                                trend_df.set_index("Batch Date")[
                                    [
                                        "Actual Churn Rate",
                                        "Predicted Churn Rate"
                                    ]
                                ]
                            )
                        # Individual historical batch inspection
                        st.divider()
                        st.subheader("Historical Batch Inspection")

                        if selected_labels:

                            detail_label = st.selectbox(
                                "Choose a batch to inspect",
                                options=selected_labels,
                                key="historical_batch_detail"
                            )

                            detail_batch = batch_options[detail_label]
                            detail_batch_id = detail_batch["batch_id"]

                            page_size = 100

                            total_detail_records = int(
                                detail_batch.get("processed_records", 0)
                            )

                            total_pages = max(
                                1,
                                (total_detail_records + page_size - 1) // page_size
                            )

                            page_number = st.number_input(
                                "Page",
                                min_value=1,
                                max_value=total_pages,
                                value=1,
                                step=1,
                                key=f"historical_page_{detail_batch_id}"
                            )

                            offset = (page_number - 1) * page_size

                            details_response = requests.get(
                                f"{API_BASE_URL}/batches/{detail_batch_id}/results",
                                params={
                                    "limit": page_size,
                                    "offset": offset
                                },
                                timeout=60
                            )

                            if details_response.ok:

                                details = details_response.json()
                                detail_records = details.get("results", [])

                                st.caption(
                                    f"Showing records {offset + 1:,}–"
                                    f"{offset + len(detail_records):,} "
                                    f"of {details.get('total_records', 0):,}"
                                )

                                if detail_records:
                                    detail_df = pd.DataFrame(detail_records)

                                    st.dataframe(
                                        detail_df,
                                        use_container_width=True,
                                        hide_index=True
                                    )
                                else:
                                    st.info("No records available on this page.")

                                st.caption(
                                    "Use the paginated table to inspect records. "
                                    "CSV export will be handled separately."
                                )

                            else:
                                st.error(
                                    f"Could not retrieve batch details: "
                                    f"{details_response.status_code}"
                                )

                        # Stream historical CSV export to a temporary file
                            if st.button(
                                "Prepare Historical Batch CSV",
                                key="prepare_historical_batch_csv"
                            ):
                                export_url = (
                                    f"{API_BASE_URL}/batches/"
                                    f"{detail_batch_id}/export"
                                )

                                try:
                                    with requests.get(
                                        export_url,
                                        stream=True,
                                        timeout=120
                                    ) as response:
                                        response.raise_for_status()

                                        with tempfile.NamedTemporaryFile(
                                            mode="wb",
                                            suffix=".csv",
                                            delete=False
                                        ) as temp_file:
                                            for chunk in response.iter_content(
                                                chunk_size=64 * 1024
                                            ):
                                                if chunk:
                                                    temp_file.write(chunk)

                                            st.session_state[
                                                "historical_csv_path"
                                            ] = temp_file.name
                                            st.session_state[
                                                "historical_csv_batch_id"
                                            ] = str(detail_batch_id)

                                    st.success("CSV prepared successfully.")

                                except requests.RequestException as exc:
                                    st.error(f"CSV export failed: {exc}")

                            csv_path = st.session_state.get(
                                "historical_csv_path"
                            )

                            if (
                                csv_path
                                and os.path.exists(csv_path)
                                and st.session_state.get("historical_csv_batch_id") == str(detail_batch_id)
                            ):
                                with open(csv_path, "rb") as csv_file:
                                    st.download_button(
                                        "Download Historical Batch CSV",
                                        data=csv_file,
                                        file_name=(
                                            f"batch_{detail_batch_id}_predictions.csv"
                                        ),
                                        mime="text/csv",
                                        key="download_historical_batch"
                                    )
                        else:
                            st.info("No batches available for inspection.")



                    else:
                        st.info(
                            "Select at least one batch with available results."
                        )

                else:
                    st.info("No historical batches found yet.")

            else:
                st.error(
                    f"Could not retrieve batch history: "
                    f"{history_response.status_code}"
                )

        except requests.RequestException as e:
            st.error(f"Historical analytics API error: {e}")

        except Exception as e:
            st.exception(e)

# ============================================================
# REAL-TIME KAFKA PREDICTION
# ============================================================

with tab_stream:
    st.subheader("Real-Time Customer Prediction")
    st.caption("Submit one customer record to the Kafka streaming pipeline.")

    col1, col2 = st.columns(2)

    with col1:
        gender = st.selectbox("Gender", ["Male", "Female"])
        SeniorCitizen = st.selectbox("Senior Citizen", [0, 1])
        Partner = st.selectbox("Partner", ["Yes", "No"])
        Dependents = st.selectbox("Dependents", ["Yes", "No"])
        tenure = st.slider("Tenure", 0, 72, 12)
        PhoneService = st.selectbox("Phone Service", ["Yes", "No"])

        MultipleLines = st.selectbox(
            "Multiple Lines",
            ["Yes", "No", "No phone service"]
        )

        InternetService = st.selectbox(
            "Internet Service",
            ["DSL", "Fiber optic", "No"]
        )

        OnlineSecurity = st.selectbox(
            "Online Security",
            ["Yes", "No", "No internet service"]
        )

    with col2:
        OnlineBackup = st.selectbox(
            "Online Backup",
            ["Yes", "No", "No internet service"]
        )

        DeviceProtection = st.selectbox(
            "Device Protection",
            ["Yes", "No", "No internet service"]
        )

        TechSupport = st.selectbox(
            "Tech Support",
            ["Yes", "No", "No internet service"]
        )

        StreamingTV = st.selectbox(
            "Streaming TV",
            ["Yes", "No", "No internet service"]
        )

        StreamingMovies = st.selectbox(
            "Streaming Movies",
            ["Yes", "No", "No internet service"]
        )

        Contract = st.selectbox(
            "Contract",
            ["Month-to-month", "One year", "Two year"]
        )

        PaperlessBilling = st.selectbox(
            "Paperless Billing",
            ["Yes", "No"]
        )

        PaymentMethod = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)"
            ]
        )

        MonthlyCharges = st.number_input(
            "Monthly Charges",
            min_value=0.0,
            value=70.0
        )

        TotalCharges = st.number_input(
            "Total Charges",
            min_value=0.0,
            value=1000.0
        )

        if st.button("Start Streaming Prediction", type="primary"):
            payload = {
                "gender": gender,
                "SeniorCitizen": SeniorCitizen,
                "Partner": Partner,
                "Dependents": Dependents,
                "tenure": tenure,
                "PhoneService": PhoneService,
                "MultipleLines": MultipleLines,
                "InternetService": InternetService,
                "OnlineSecurity": OnlineSecurity,
                "OnlineBackup": OnlineBackup,
                "DeviceProtection": DeviceProtection,
                "TechSupport": TechSupport,
                "StreamingTV": StreamingTV,
                "StreamingMovies": StreamingMovies,
                "Contract": Contract,
                "PaperlessBilling": PaperlessBilling,
                "PaymentMethod": PaymentMethod,
                "MonthlyCharges": MonthlyCharges,
                "TotalCharges": TotalCharges
            }

            try:
                response = requests.post(
                    f"{API_BASE_URL}/predict",
                    json=payload,
                    timeout=30
                )

                if response.ok:
                    result = response.json()
                    event_id = result["event_id"]

                    st.session_state["last_submitted_event_id"] = event_id

                    st.success("Event successfully published to Kafka.")
                    st.write("Event ID:", event_id)

                    completed_result = None
                    failed_result = None

                    with st.spinner("Waiting for Kafka consumer processing..."):
                        for attempt in range(15):
                            status_response = requests.get(
                                f"{API_BASE_URL}/events/{event_id}",
                                timeout=10
                            )

                            if status_response.ok:
                                event_status = status_response.json()

                                if event_status["status"] == "completed":
                                    completed_result = event_status
                                    break

                                if event_status["status"] == "failed":
                                    failed_result = event_status
                                    break

                            time.sleep(2)

                    if completed_result:
                        st.session_state["last_stream_prediction"] = completed_result
                        st.success("Kafka prediction completed successfully.")

                    elif failed_result:
                        st.error(
                            f"Kafka processing failed: "
                            f"{failed_result.get('error', 'Unknown error')}"
                        )

                    else:
                        st.info(
                            "Your event is still processing. "
                            "Use Refresh Latest Prediction to check again."
                        )

                else:
                    st.error(
                        f"API Error ({response.status_code}): {response.text}"
                    )

            except requests.RequestException as e:
                st.error(f"Streaming API error: {e}")

    st.divider()
    st.subheader("Latest Streaming Prediction")

    if st.button("Refresh Latest Prediction", key="refresh_latest"):
        st.rerun()

    try:
        event_id = st.session_state.get("last_submitted_event_id")

        if not event_id:
            st.info("Submit a streaming prediction to see its result here.")

        else:
            response = requests.get(
                f"{API_BASE_URL}/events/{event_id}",
                timeout=10
            )

            if response.ok:
                result = response.json()

                if result.get("status") == "completed":
                    probability = result["probability"]

                    st.caption(f"Event ID: {result.get('event_id', 'N/A')}")

                    if result["prediction"] == "Yes":
                        st.error(
                            f"Customer will churn — {probability}% probability"
                        )
                    else:
                        st.success(
                            f"Customer will stay — {probability}% churn probability"
                        )

                    st.caption(
                        f"Model: {result.get('model_version', 'N/A')}"
                    )

                elif result.get("status") == "processing":
                    st.info("Your event is waiting for Kafka consumer processing.")

                elif result.get("status") == "failed":
                    st.error(result.get("error", "Kafka processing failed."))

                else:
                    st.info("No streaming prediction available yet.")

            else:
                st.warning(f"Could not fetch prediction: {response.status_code}")

    except requests.RequestException as e:
        st.warning(f"Error fetching prediction: {e}")

    # ============================================================
    # REAL-TIME STREAMING ANALYTICS
    # ============================================================

    st.divider()
    st.subheader("Live Streaming Analytics")
    st.caption("Aggregated analytics from Kafka predictions stored in PostgreSQL.")

    if st.button("Refresh Real-Time Analytics", key="refresh_realtime_analytics"):
        st.rerun()

    try:
        analytics_response = requests.get(
            f"{API_BASE_URL}/analytics/realtime",
            timeout=15
        )

        if analytics_response.ok:
            analytics = analytics_response.json()

            summary = analytics["summary"]
            risk = analytics["risk_distribution"]

            # KPI cards
            st.markdown("### Streaming Overview")

            c1, c2, c3, c4 = st.columns(4)

            c1.metric(
                "Total Predictions",
                summary["total_predictions"]
            )

            c2.metric(
                "Predicted Churn",
                summary["churn_predictions"]
            )

            c3.metric(
                "Average Churn Probability",
                f'{summary["average_churn_probability"]:.2f}%'
            )

            c4.metric(
                "Predicted Churn Rate",
                f'{summary["predicted_churn_rate"]:.2f}%'
            )

            # Risk distribution
            st.markdown("### Customer Risk Distribution")

            risk_df = pd.DataFrame({
                "Risk Level": ["Low", "Medium", "High"],
                "Customers": [
                    risk["low"],
                    risk["medium"],
                    risk["high"]
                ]
            })

            col1, col2 = st.columns(2)

            with col1:
                st.bar_chart(
                    risk_df.set_index("Risk Level"),
                    y="Customers"
                )

            with col2:
                st.metric("Low Risk", risk["low"])
                st.metric("Medium Risk", risk["medium"])
                st.metric("High Risk", risk["high"])

            # Hourly activity
            st.markdown("### Hourly Prediction Activity")

            hourly_df = pd.DataFrame(
                analytics.get("hourly_activity", [])
            )

            if not hourly_df.empty:
                hourly_df["hour"] = pd.to_datetime(
                    hourly_df["hour"]
                )

                hourly_df = hourly_df.set_index("hour")

                st.line_chart(
                    hourly_df[["total", "churn"]]
                )
            else:
                st.info("No prediction activity in the last 24 hours.")

            # Recent events
            st.markdown("### Recent Streaming Events")

            recent_df = pd.DataFrame(
                analytics.get("recent_events", [])
            )

            if not recent_df.empty:
                st.dataframe(
                    recent_df,
                    use_container_width=True,
                    hide_index=True
                )
            else:
                st.info("No streaming events available.")

        else:
            st.error(
                f"Analytics API error: {analytics_response.status_code}"
            )

    except requests.RequestException as e:
        st.error(f"Could not load real-time analytics: {e}")

    except Exception as e:
        st.error(f"Real-time analytics error: {e}")
    # ============================================================
    # KAFKA CONSUMER PERFORMANCE MONITORING
    # ============================================================

    st.divider()
    st.header("Kafka Consumer Performance")
    st.caption(
        "Monitoring producer activity, consumer processing, "
        "latency and failures using PostgreSQL metrics."
    )

    if st.button("Refresh Kafka Monitoring", key="refresh_kafka"):
        st.rerun()

    try:
        kafka_response = requests.get(
            f"{API_BASE_URL}/analytics/kafka",
            timeout=15
        )

        if kafka_response.ok:
            kafka_data = kafka_response.json()
            kafka_summary = kafka_data["summary"]

            # KPI cards
            st.subheader("Event Processing Overview")

            k1, k2, k3, k4 = st.columns(4)

            k1.metric("Produced", kafka_summary["produced"])
            k2.metric("Consumed", kafka_summary["consumed"])
            k3.metric("Duplicates", kafka_summary["duplicates"])
            k4.metric("Failed", kafka_summary["failed"])

            # Processing performance
            st.subheader("Consumer Performance")

            p1, p2, p3 = st.columns(3)

            p1.metric(
                "Processing Success Rate",
                f'{kafka_summary["processing_success_rate"]:.2f}%'
            )

            p2.metric(
                "Average Latency",
                f'{kafka_summary["average_latency_ms"]:.2f} ms'
            )

            p3.metric(
                "Maximum Latency",
                f'{kafka_summary["maximum_latency_ms"]} ms'
            )

            st.caption(
                "Success rate = consumed / (consumed + failed). "
                "Duplicate events are excluded."
            )

            # Throughput
            st.subheader("Consumer Throughput")

            throughput_df = pd.DataFrame(kafka_data.get("throughput", []))

            if not throughput_df.empty:
                throughput_df["minute"] = pd.to_datetime(
                    throughput_df["minute"], utc=True
                )

                throughput_df = throughput_df.set_index("minute")

                full_range = pd.date_range(
                    end=pd.Timestamp.now(tz="UTC").floor("min"),
                    periods=60,
                    freq="min"
                )

                throughput_df = throughput_df.reindex(
                    full_range, fill_value=0
                )

                throughput_df.index.name = "minute"

                st.bar_chart(
                    throughput_df["events"],
                    y_label="Events per minute"
                )
            else:
                st.info("No successfully consumed events in the last hour.")
                # Recent failures
                st.subheader("Failure History")

                failures_df = pd.DataFrame(
                    kafka_data.get("failure_history", [])
                )

                if not failures_df.empty:
                    st.dataframe(
                        failures_df,
                        use_container_width=True,
                        hide_index=True
                    )
                else:
                    st.success("No recorded failures.")

            # Recent event activity
            st.subheader("Recent Kafka Events")

            recent_metrics_df = pd.DataFrame(
                kafka_data.get("recent_events", [])
            )

            if not recent_metrics_df.empty:
                st.dataframe(
                    recent_metrics_df,
                    use_container_width=True,
                    hide_index=True
                )
            else:
                st.info("No Kafka monitoring events available.")

        else:
            st.error(
                f"Kafka monitoring API error: "
                f"{kafka_response.status_code}"
            )

    except requests.RequestException as e:
        st.error(f"Kafka monitoring connection error: {e}")

    except Exception as e:
        st.error(f"Kafka monitoring error: {e}")
    # ============================================================
    # CHURN DRIVER ANALYSIS
    # ============================================================

    with tab_drivers:
        st.header("Customer Churn Driver Analysis")
        st.caption(
            "Statistical analysis of unique customers with actual churn labels."
        )

        if st.button("Refresh Churn Analysis", key="refresh_churn_drivers"):
            st.rerun()

        try:
            drivers_response = requests.get(
                f"{API_BASE_URL}/analytics/churn-drivers",
                timeout=30
            )

            statistics_response = requests.get(
                f"{API_BASE_URL}/analytics/churn-statistics",
                timeout=60
            )

            if not drivers_response.ok:
                st.error(
                    f"Churn drivers API error: {drivers_response.status_code}"
                )

            elif not statistics_response.ok:
                st.error(
                    f"Statistical analysis API error: "
                    f"{statistics_response.status_code}"
                )

            else:
                drivers = drivers_response.json()
                statistics = statistics_response.json()

                summary = drivers["summary"]

                # Overall KPIs
                st.subheader("Overall Churn Overview")

                c1, c2, c3 = st.columns(3)

                c1.metric(
                    "Unique Customers",
                    f'{summary["total_customers"]:,}'
                )

                c2.metric(
                    "Churned Customers",
                    f'{summary["churned_customers"]:,}'
                )

                c3.metric(
                    "Overall Churn Rate",
                    f'{summary["overall_churn_rate"]:.2f}%'
                )

                st.divider()

                # Segment analysis
                st.subheader("Churn Rate by Customer Segment")

                segments = drivers["segments"]

                segment_labels = {
                    "contract": "Contract Type",
                    "tenure_group": "Customer Tenure",
                    "payment_method": "Payment Method",
                    "internet_service": "Internet Service"
                }

                for feature, title in segment_labels.items():

                    segment_df = pd.DataFrame(segments.get(feature, []))

                    if segment_df.empty:
                        continue

                    st.markdown(f"### {title}")

                    segment_df = segment_df.sort_values(
                        "churn_rate",
                        ascending=False
                    )

                    chart_df = segment_df.set_index("segment")[
                        ["churn_rate"]
                    ]

                    st.bar_chart(
                        chart_df,
                        y="churn_rate",
                        y_label="Churn Rate (%)"
                    )

                    display_df = segment_df.rename(columns={
                        "segment": "Segment",
                        "customers": "Customers",
                        "churned": "Churned Customers",
                        "churn_rate": "Churn Rate (%)"
                    })

                    st.dataframe(
                        display_df.round(2),
                        use_container_width=True,
                        hide_index=True
                    )

                st.divider()

                # Statistical tests
                st.subheader("Statistical Significance & Effect Sizes")

                st.caption(
                    "Categorical variables: Chi-square test and Cramér's V. "
                    "Numerical variables: Mann–Whitney U and rank-biserial "
                    "correlation. P-values are adjusted using Benjamini–Hochberg FDR."
                )

                tests_df = pd.DataFrame(statistics["tests"])

                if not tests_df.empty:

                    tests_display = tests_df.copy()

                    tests_display["p_value"] = tests_display["p_value"].apply(
                        lambda x: f"{x:.3e}"
                    )

                    tests_display["adjusted_p_value"] = (
                        tests_display["adjusted_p_value"].apply(
                            lambda x: f"{x:.3e}"
                        )
                    )

                    tests_display["significant"] = (
                        tests_display["significant"].map({
                            True: "Yes",
                            False: "No"
                        })
                    )

                    tests_display = tests_display.rename(columns={
                        "feature": "Feature",
                        "test": "Statistical Test",
                        "statistic": "Test Statistic",
                        "p_value": "P-value",
                        "effect_size": "Effect Size",
                        "effect_measure": "Effect Measure",
                        "adjusted_p_value": "Adjusted P-value",
                        "significant": "Significant?"
                    })

                    st.dataframe(
                        tests_display,
                        use_container_width=True,
                        hide_index=True
                    )

                    st.caption(
                        f'Sample size: {statistics["sample_size"]:,} | '
                        f'Significance threshold: '
                        f'{statistics["significance_threshold"]} | '
                        f'Correction: {statistics["correction"]}'
                    )

                # Numerical group comparisons
                st.divider()
                st.subheader("Numerical Feature Comparison")

                numerical_df = pd.DataFrame([
                    {
                        "Feature": item["feature"],
                        "Churned Median": item.get("churned_median"),
                        "Retained Median": item.get("retained_median"),
                        "Rank-biserial Correlation": item["effect_size"]
                    }
                    for item in statistics["tests"]
                    if item["test"] == "Mann-Whitney U"
                ])

                if not numerical_df.empty:
                    st.dataframe(
                        numerical_df.round(3),
                        use_container_width=True,
                        hide_index=True
                    )

                # Business interpretation
                st.divider()
                st.subheader("Business Interpretation")

                st.markdown("""
                **Key observations from this customer dataset:**

                - Month-to-month customers have substantially higher churn
                than customers on longer contracts.
                - Customers with shorter tenure show higher churn rates.
                - Electronic-check users have a higher observed churn rate.
                - Fiber-optic customers show higher churn than DSL customers.
                - Churned customers have lower median tenure and total charges,
                but higher median monthly charges.

                **Suggested business actions:**

                1. Prioritize retention outreach for high-risk,
                month-to-month customers.
                2. Improve onboarding and engagement during the first
                12 months of a customer's tenure.
                3. Investigate service experience and pricing concerns
                among fiber-optic customers.
                4. Review payment experience and friction for
                electronic-check customers.

                These findings describe associations in the observed dataset.
                They do not establish that these factors cause churn.
                """)

        except requests.RequestException as e:
            st.error(f"Churn analytics API connection error: {e}")

        except Exception as e:
            st.error(f"Churn analysis error: {e}")
