
"""Streamlit dashboard for scoring replayed network flow records."""

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from zerodayshield.replay import score_frame

st.set_page_config(page_title="ZeroDayShield Replay", page_icon="🛡️", layout="wide")
st.title("ZeroDayShield · Flow Replay")
st.caption(
    "Scores flow records with a frozen benign-trained detector. "
    "An alert is an anomaly lead, not proof of an attack."
)

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
LOCAL_FLOW_FILE = PROJECT_ROOT / "data" / "processed" / "flows.parquet"

# Model upload and locally trained models
model_file = st.sidebar.file_uploader(
    "Model bundle (.joblib)", type=["joblib"]
)

local_models = {
    "Isolation Forest": PROJECT_ROOT / "models" / "replay.joblib",
    "PCA reconstruction": PROJECT_ROOT / "models" / "replay_pca.joblib",
    "IF + PCA score fusion": PROJECT_ROOT / "models" / "replay_fusion.joblib",
    "Autoencoder": PROJECT_ROOT / "models" / "replay_autoencoder.joblib",
}

available_models = [
    name for name, path in local_models.items() if path.exists()
]

selected_model = st.sidebar.selectbox(
    "Or select a locally trained model",
    ["Upload a model"] + available_models,
)

compare_all = st.sidebar.checkbox("Compare all available local models")

# Dataset upload is optional. If not uploaded, use the local Parquet file.
flow_file = st.sidebar.file_uploader(
    "Flow records (.csv or .parquet)", type=["csv", "parquet"]
)

if flow_file is not None:
    flow_source = flow_file
    st.sidebar.success("Using uploaded dataset.")
elif LOCAL_FLOW_FILE.exists():
    flow_source = LOCAL_FLOW_FILE
    st.sidebar.success("Using local dataset: flows.parquet")
else:
    flow_source = None
    st.sidebar.warning("No local dataset found. Please upload a CSV or Parquet file.")

def load_flow_data(source):
    filename = getattr(source, "name", str(source)).lower()

    if filename.endswith(".parquet"):
        return pd.read_parquet(source)

    return pd.read_csv(source, low_memory=False)


has_flow = flow_source is not None

# Model comparison
if compare_all and has_flow:
    try:
        with st.spinner("Loading dataset and comparing available models..."):
            frame = load_flow_data(flow_source)

            rows = []

            for model_name, model_path in local_models.items():
                if not model_path.exists():
                    continue

                bundle = joblib.load(model_path)
                scored = score_frame(frame, bundle)
                alerts = scored["alert"].astype(bool)

                if "Label" in frame:
                    attack_rows = (
                        frame["Label"].astype(str).str.casefold() != "benign"
                    )
                    benign_rows = ~attack_rows

                    attack_recall = (
                        float(alerts[attack_rows].mean())
                        if attack_rows.any() else float("nan")
                    )
                    benign_fpr = (
                        float(alerts[benign_rows].mean())
                        if benign_rows.any() else float("nan")
                    )
                else:
                    attack_recall = benign_fpr = float("nan")

                rows.append({
                    "Model": model_name,
                    "Alerts": int(alerts.sum()),
                    "Alert rate": float(alerts.mean()),
                    "Attack recall": attack_recall,
                    "Benign FPR": benign_fpr,
                })

        comparison = pd.DataFrame(rows)

        st.subheader("Model comparison on this replay file")

        if "Label" not in frame:
            st.info("This file has no labels, so attack recall and benign FPR cannot be calculated.")
        else:
            st.caption(
                "Labels are used only to calculate summary metrics after scoring."
            )

        st.dataframe(
            comparison.style.format({
                "Alert rate": "{:.2%}",
                "Attack recall": "{:.2%}",
                "Benign FPR": "{:.2%}",
            }),
            use_container_width=True,
        )

        chart_columns = ["Attack recall", "Benign FPR"]
        st.bar_chart(comparison.set_index("Model")[chart_columns])

        st.download_button(
            "Download comparison CSV",
            comparison.to_csv(index=False),
            "model_comparison.csv",
            "text/csv",
        )

    except Exception as exc:
        st.error(f"Could not compare models: {exc}")

# Single-model replay
elif (model_file or selected_model != "Upload a model") and has_flow:
    try:
        with st.spinner("Loading model and scoring network flows..."):
            bundle = joblib.load(
                model_file if model_file else local_models[selected_model]
            )

            frame = load_flow_data(flow_source)
            scored = score_frame(frame, bundle)

        alerts = scored[scored.alert]

        m1, m2, m3 = st.columns(3)

        model_display = {
            "isolation_forest": "Isolation Forest",
            "pca": "PCA reconstruction",
            "rank_fusion": "IF + PCA score fusion",
            "autoencoder": "Autoencoder",
        }

        m1.metric(
            "Model",
            model_display.get(bundle["model"], bundle["model"]),
        )
        m2.metric("Alerts", f"{len(alerts):,}")
        m3.metric("Flows scored", f"{len(scored):,}")

        st.caption(
            f"Alert rate: {100 * len(alerts) / max(1, len(scored)):.2f}% "
            f"· Calibration target: {bundle['target_fpr']:.1%} FPR"
        )

        if "Label" in scored:
            known_attack = (
                scored["Label"].astype(str).str.casefold() != "benign"
            )
            benign_rows = ~known_attack

            attack_recall = (
                float(scored.loc[known_attack, "alert"].mean())
                if known_attack.any() else float("nan")
            )
            benign_fpr = (
                float(scored.loc[benign_rows, "alert"].mean())
                if benign_rows.any() else float("nan")
            )

            st.subheader("Replay check against supplied labels")
            st.caption(
                "Labels are used only to summarize this labeled replay file; "
                "the detector did not use them to create its alerts."
            )

            c1, c2, c3 = st.columns(3)
            c1.metric("Labeled attack flows", f"{int(known_attack.sum()):,}")
            c2.metric(
                "Attack recall",
                f"{attack_recall:.1%}" if known_attack.any() else "N/A",
            )
            c3.metric(
                "Benign false-positive rate",
                f"{benign_fpr:.2%}" if benign_rows.any() else "N/A",
            )

        if "attack_family" in scored:
            st.subheader("Recall by supplied family (offline labeled replay only)")
            st.dataframe(
                scored.groupby("attack_family").alert.mean()
                .rename("alert_rate")
                .sort_values(ascending=False),
                use_container_width=True,
            )

        st.subheader("Recent anomaly alerts")
        st.dataframe(alerts.head(500), use_container_width=True)

        st.download_button(
            "Download scored replay CSV",
            scored.to_csv(index=False),
            "zerodayshield_alerts.csv",
            "text/csv",
        )

        with st.expander("Model and input compatibility"):
            st.write({
                "model": bundle["model"],
                "target calibration FPR": bundle["target_fpr"],
                "features": len(bundle["feature_names"]),
                "feature names": bundle["feature_names"],
            })

    except Exception as exc:
        st.error(f"Could not score this file: {exc}")

else:
    st.info(
        "Select or upload a trained model and provide a flow CSV/Parquet. "
        "The local processed dataset is selected automatically when available."
    )
