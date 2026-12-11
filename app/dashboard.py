
import streamlit as st
import sys
import joblib
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# -----------------------------------------
# 1. Project paths and configuration
# -----------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(BASE_DIR))

from src.predict import predict_disaster

st.set_page_config(
    page_title="Neural-XGBoost Disaster Prediction",
    page_icon="🌍",
    layout="wide"
)

# -----------------------------------------
# 2. Custom styling
# -----------------------------------------

st.markdown("""
<style>
.main {
    background-color: #f5f7fb;
}
.title {
    font-size: 34px;
    font-weight: bold;
    color: #17365D;
}
.subtitle {
    color: #64748b;
    font-size: 16px;
}
.metric-card {
    background-color: white;
    padding: 20px;
    border-radius: 12px;
    box-shadow: 0 2px 8px rgba(0,0,0,0.06);
}
</style>
""", unsafe_allow_html=True)

# -----------------------------------------
# 3. Sidebar navigation
# -----------------------------------------

st.sidebar.title("🌍 Neural-XGBoost")

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Disaster Prediction",
        "Model Performance",
        "Research Visualizations",
        "Interactive Disaster Map"
    ]
)

st.sidebar.markdown("---")
st.sidebar.caption("Hybrid Neural Network + XGBoost")

# -----------------------------------------
# 4. Home page
# -----------------------------------------

if page == "Home":

    st.markdown(
        '<div class="title">Neural-XGBoost Disaster Prediction System</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">A hybrid machine learning approach for disaster classification and management support.</div>',
        unsafe_allow_html=True
    )

    st.markdown("---")

    col1, col2, col3 = st.columns(3)

    col1.metric("Hybrid Model Accuracy", "92.68%")
    col2.metric("Disaster Categories", "3")
    col3.metric("Test Records", "2,529")

    st.markdown("### About the Project")

    st.write("""
    This project combines a Neural Network feature extractor
    with an XGBoost classifier to classify historical disaster records.

    The system supports classification of three disaster categories:
    """)

    c1, c2, c3 = st.columns(3)

    c1.info("🌊 Flood")
    c2.warning("🌎 Earthquake")
    c3.error("🔥 Wildfire")

    st.markdown("### System Architecture")

    st.code("""
    Historical Disaster Dataset
              |
              v
       Data Preprocessing
              |
              v
       Neural Network
       Feature Extraction
              |
              v
          XGBoost
        Classification
              |
              v
       Prediction Result
    """)

    st.caption(
        "This is a historical-record classification system, "
        "not a real-time disaster forecasting service."
    )

# -----------------------------------------
# 5. Disaster prediction page
# -----------------------------------------

elif page == "Disaster Prediction":

    st.title("🔍 Disaster Classification")

    st.write(
        "Enter disaster-record details to classify the record "
        "using the trained hybrid model."
    )

    with st.form("prediction_form"):

        col1, col2 = st.columns(2)

        with col1:

            country = st.text_input(
                "Country",
                value="India"
            )

            region = st.text_input(
                "Region",
                value="Southern Asia"
            )

            year = st.number_input(
                "Start Year",
                min_value=1900,
                max_value=2026,
                value=2024
            )

            month = st.selectbox(
                "Start Month",
                list(range(1, 13)),
                index=5
            )

        with col2:

            magnitude = st.number_input(
                "Magnitude",
                min_value=0.0,
                value=100.0
            )

            magnitude_scale = st.text_input(
                "Magnitude Scale",
                value="Km2"
            )

            latitude = st.number_input(
                "Latitude",
                min_value=-90.0,
                max_value=90.0,
                value=17.385
            )

            longitude = st.number_input(
                "Longitude",
                min_value=-180.0,
                max_value=180.0,
                value=78.486
            )

        submitted = st.form_submit_button(
            "Predict Disaster",
            use_container_width=True
        )

    if submitted:

        input_data = {
            "Country": country,
            "Region": region,
            "Start Year": year,
            "Start Month": month,
            "Magnitude": magnitude,
            "Magnitude Scale": magnitude_scale,
            "Latitude": latitude,
            "Longitude": longitude
        }

        try:

            with st.spinner("Analyzing disaster record..."):

                result = predict_disaster(input_data)

            st.markdown("---")
            st.subheader("Prediction Result")

            st.success(
                f"Predicted Category: {result['prediction']}"
            )

            st.metric(
                "Model Confidence",
                f"{result['confidence']:.2f}%"
            )

            st.markdown("### Class Probabilities")

            probability_df = pd.DataFrame({
                "Disaster": list(result["probabilities"].keys()),
                "Probability": list(result["probabilities"].values())
            })

            st.bar_chart(
                probability_df.set_index("Disaster")
            )

            st.caption(
                "These are model confidence scores for the supplied "
                "record, not probabilities of a future disaster."
            )

        except Exception as e:

            st.error(f"Prediction failed: {e}")

# -----------------------------------------
# 6. Model performance page
# -----------------------------------------

elif page == "Model Performance":

    st.title("📊 Model Performance Comparison")

    results = {
        "Model": [
            "Hybrid Neural-XGBoost",
            "Baseline XGBoost",
            "Improved XGBoost"
        ],
        "Accuracy": [
            92.68,
            92.88,
            91.34
        ],
        "Macro F1": [
            0.83,
            0.8241,
            0.8135
        ],
        "Macro Recall": [
            0.86,
            0.8498,
            0.87
        ]
    }

    df = pd.DataFrame(results)

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True
    )

    st.markdown("### Accuracy Comparison")

    st.bar_chart(
        df.set_index("Model")[["Accuracy"]]
    )

    st.markdown("### Macro F1 Comparison")

    st.bar_chart(
        df.set_index("Model")[["Macro F1"]]
    )

    st.markdown("### Research Observation")

    st.info("""
    The hybrid model achieved a macro F1-score of approximately 0.83.
    The baseline XGBoost achieved slightly higher accuracy.
    The weighted XGBoost experiment improved Wildfire recall but
    reduced its precision and overall accuracy.
    """)

# -----------------------------------------
# 7. Research visualization page
# -----------------------------------------

elif page == "Research Visualizations":

    st.title("📈 Research Visualizations")

    plots_dir = BASE_DIR / "outputs" / "plots"

    plot_files = {
        "Accuracy Comparison": "accuracy_comparison.png",
        "Macro F1 Comparison": "macro_f1_comparison.png",
        "Wildfire Comparison": "wildfire_comparison.png",
        "Hybrid Confusion Matrix": "hybrid_neural_xgboost_confusion_matrix.png",
        "Baseline Confusion Matrix": "baseline_xgboost_confusion_matrix.png",
        "Improved Confusion Matrix": "improved_xgboost_confusion_matrix.png"
    }

    for title, filename in plot_files.items():

        image_path = plots_dir / filename

        if image_path.exists():

            st.subheader(title)
            st.image(
                str(image_path),
                use_container_width=True
            )

        else:

            st.warning(
                f"Visualization not found: {filename}"
            )

# -----------------------------------------
# 8. Interactive Disaster Map
# -----------------------------------------

elif page == "Interactive Disaster Map":

    import pydeck as pdk

    st.title("🌍 Interactive Historical Disaster Map")

    st.write(
        "Explore historical Flood, Earthquake and Wildfire records "
        "using geographical filters."
    )

    dataset_path = BASE_DIR / "dataset" / "selected_disasters.csv"

    if not dataset_path.exists():

        st.error("Dataset file not found: dataset/selected_disasters.csv")

    else:

        df = pd.read_csv(dataset_path)

        required_columns = [
            "Disaster Type",
            "Country",
            "Start Year",
            "Latitude",
            "Longitude"
        ]

        missing_columns = [
            col for col in required_columns if col not in df.columns
        ]

        if missing_columns:

            st.error(f"Missing dataset columns: {missing_columns}")

        else:

            df = df.dropna(
                subset=["Disaster Type", "Country", "Latitude", "Longitude"]
            ).copy()

            df["Start Year"] = pd.to_numeric(
                df["Start Year"], errors="coerce"
            )

            df["Latitude"] = pd.to_numeric(
                df["Latitude"], errors="coerce"
            )

            df["Longitude"] = pd.to_numeric(
                df["Longitude"], errors="coerce"
            )

            df = df.dropna(
                subset=["Start Year", "Latitude", "Longitude"]
            )

            df = df[
                df["Latitude"].between(-90, 90)
                & df["Longitude"].between(-180, 180)
            ]

            # Filters
            col1, col2, col3 = st.columns(3)

            with col1:

                disaster_options = sorted(
                    df["Disaster Type"].astype(str).unique()
                )

                selected_disasters = st.multiselect(
                    "Select Disaster Type",
                    disaster_options,
                    default=disaster_options
                )

            with col2:

                country_options = sorted(
                    df["Country"].astype(str).unique()
                )

                selected_countries = st.multiselect(
                    "Select Country",
                    country_options,
                    default=country_options
                )

            with col3:

                min_year = int(df["Start Year"].min())
                max_year = int(df["Start Year"].max())

                selected_years = st.slider(
                    "Select Year Range",
                    min_value=min_year,
                    max_value=max_year,
                    value=(min_year, max_year)
                )

            # Apply filters
            filtered_df = df[
                df["Disaster Type"].astype(str).isin(selected_disasters)
                & df["Country"].astype(str).isin(selected_countries)
                & df["Start Year"].between(
                    selected_years[0],
                    selected_years[1]
                )
            ].copy()

            st.markdown("---")

            st.subheader("Disaster Statistics")

            metric1, metric2, metric3 = st.columns(3)

            metric1.metric(
                "Historical Records",
                f"{len(filtered_df):,}"
            )

            metric2.metric(
                "Countries",
                f"{filtered_df['Country'].nunique():,}"
            )

            metric3.metric(
                "Disaster Categories",
                f"{filtered_df['Disaster Type'].nunique():,}"
            )

            if filtered_df.empty:

                st.warning("No disaster records match your filters.")

            else:

                # Color markers by disaster category
                color_map = {
                    "Flood": [0, 100, 255, 180],
                    "Earthquake": [255, 80, 80, 180],
                    "Wildfire": [255, 165, 0, 180]
                }

                filtered_df["color"] = filtered_df[
                    "Disaster Type"
                ].apply(
                    lambda x: color_map.get(
                        str(x),
                        [120, 120, 120, 180]
                    )
                )

                st.subheader("Geographical Distribution")

                map_layer = pdk.Layer(
                    "ScatterplotLayer",
                    data=filtered_df,
                    get_position="[Longitude, Latitude]",
                    get_fill_color="color",
                    get_radius=50000,
                    pickable=True,
                    auto_highlight=True
                )

                view_state = pdk.ViewState(
                    latitude=float(filtered_df["Latitude"].mean()),
                    longitude=float(filtered_df["Longitude"].mean()),
                    zoom=1.5,
                    pitch=0
                )

                deck = pdk.Deck(
                    layers=[map_layer],
                    initial_view_state=view_state,
                    tooltip={
                        "html": (
                            "<b>Disaster:</b> {Disaster Type}<br/>"
                            "<b>Country:</b> {Country}<br/>"
                            "<b>Year:</b> {Start Year}"
                        ),
                        "style": {
                            "backgroundColor": "steelblue",
                            "color": "white"
                        }
                    }
                )

                st.pydeck_chart(
                    deck,
                    width="stretch",
                    height=600
                )

                st.subheader("Filtered Disaster Records")

                st.dataframe(
                    filtered_df[
                        [
                            "Disaster Type",
                            "Country",
                            "Start Year",
                            "Latitude",
                            "Longitude"
                        ]
                    ],
                    width="stretch",
                    hide_index=True
                )

                csv_data = filtered_df.to_csv(index=False).encode("utf-8")

                st.download_button(
                    "Download Filtered Disaster Data",
                    data=csv_data,
                    file_name="filtered_disaster_records.csv",
                    mime="text/csv"
                )


# -----------------------------------------
# 8. Footer
# -----------------------------------------

st.sidebar.markdown("---")
st.sidebar.caption("Neural-XGBoost Research Project | 2026")
