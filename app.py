
import os
import json
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
import plotly.express as px
import plotly.graph_objects as go

from PIL import Image

# 1. KONFIGURASI HALAMAN

st.set_page_config(
    page_title="Chicken Health AI",
    page_icon="🐔",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 2. KONFIGURASI FILE

CLASS_PATH = "class_names.json"
COMPARISON_PATH = "model_comparison.csv"

MODEL_PATHS = {
    "MobileNetV2": "models/mobilenetv2.keras",
    "EfficientNetB0": "models/efficientnetb0.keras"
}

# 3. CUSTOM CSS

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: #F3F6FA;
}

[data-testid="stSidebar"] {
    background: #14283F;
}

[data-testid="stSidebar"] * {
    color: #E8F0F7;
}

[data-testid="stSidebar"] .stRadio label {
    color: #E8F0F7;
}

.main-title {
    color: #14283F;
    font-size: 34px;
    font-weight: 800;
    letter-spacing: -1px;
}

.main-subtitle {
    color: #718096;
    font-size: 14px;
    margin-top: -8px;
}

.hero {
    background: linear-gradient(120deg, #14283F, #1D4960);
    padding: 30px;
    border-radius: 18px;
    color: white;
    margin-bottom: 22px;
}

.hero-label {
    color: #8ED8CE;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 2px;
}

.hero-title {
    color: white;
    font-size: 30px;
    font-weight: 800;
    margin-top: 8px;
}

.hero-description {
    color: #D2E0EA;
    font-size: 14px;
    max-width: 700px;
}

.section-heading {
    color: #14283F;
    font-size: 21px;
    font-weight: 800;
    margin-top: 12px;
}

.metric-card {
    background: white;
    border: 1px solid #E3EAF1;
    border-radius: 14px;
    padding: 18px;
    min-height: 112px;
}

.metric-label {
    color: #718096;
    font-size: 12px;
    font-weight: 700;
    text-transform: uppercase;
}

.metric-value {
    color: #14283F;
    font-size: 25px;
    font-weight: 800;
    margin-top: 8px;
}

.metric-note {
    color: #159E91;
    font-size: 11px;
    margin-top: 4px;
}

.info-card {
    background: white;
    border: 1px solid #E3EAF1;
    border-radius: 14px;
    padding: 20px;
    min-height: 170px;
}

.info-card h3 {
    color: #14283F;
    font-size: 18px;
}

.info-card p {
    color: #718096;
    font-size: 13px;
    line-height: 1.7;
}

div[data-testid="stMetric"] {
    background: white;
    border: 1px solid #E3EAF1;
    border-radius: 14px;
    padding: 16px;
}

div[data-testid="stFileUploader"] {
    background: white;
    border: 1px dashed #A9BACB;
    border-radius: 14px;
    padding: 15px;
}

.stButton button {
    background: #159E91;
    color: white;
    border: none;
    border-radius: 9px;
    font-weight: 700;
    padding: 10px 20px;
}

.stButton button:hover {
    background: #117F75;
    color: white;
    border: none;
}

div[data-testid="stTabs"] button {
    font-weight: 700;
}

.footer {
    text-align: center;
    color: #8795A5;
    font-size: 12px;
    padding: 20px;
}
/* PAKSA SEMUA TULISAN MENJADI HITAM PEKAT */
.stApp,
.stApp p,
.stApp span,
.stApp label,
.stApp li,
.stApp h1,
.stApp h2,
.stApp h3,
.stApp h4,
.stApp strong,
.stMarkdown,
.stMarkdown p,
.stMarkdown span,
[data-testid="stMetricLabel"],
[data-testid="stMetricValue"],
[data-testid="stMetricDelta"],
[data-testid="stWidgetLabel"],
[data-testid="stFileUploader"] *,
[data-testid="stDataFrame"] * {
    color: #000000 !important;
}

/* SIDEBAR JADI TERANG AGAR TULISAN HITAM TERBACA */
[data-testid="stSidebar"] {
    background: #FFFFFF !important;
}

[data-testid="stSidebar"] * {
    color: #000000 !important;
}

/* HERO TETAP PUTIH AGAR KONTRAS */
.hero,
.hero * {
    color: #FFFFFF !important;
}

.hero .hero-label {
    color: #8ED8CE !important;
}

.hero .hero-description {
    color: #FFFFFF !important;
}

/* TOMBOL TETAP PUTIH */
.stButton button,
.stButton button * {
    color: #FFFFFF !important;
}
</style>
""", unsafe_allow_html=True)

# 4. MEMBACA NAMA KELAS

@st.cache_data
def load_class_names():

    with open(CLASS_PATH, "r", encoding="utf-8") as file:
        data = json.load(file)

    if isinstance(data, list):
        return data

    if isinstance(data, dict):

        if "class_names" in data:
            return data["class_names"]

        if all(isinstance(v, int) for v in data.values()):
            return [
                name for name, index in sorted(
                    data.items(),
                    key=lambda item: item[1]
                )
            ]

        if all(str(k).isdigit() for k in data.keys()):
            return [
                data[k]
                for k in sorted(data.keys(), key=int)
            ]

        return list(data.values())

    raise ValueError("Format class_names.json tidak valid.")


try:
    class_names = load_class_names()

except Exception as e:
    st.error(f"Gagal membaca class_names.json: {e}")
    st.stop()

# 5. LOAD MODEL

@st.cache_resource
def load_model(model_path):
    return tf.keras.models.load_model(model_path)

# 6. MEMBACA DATA EVALUASI

@st.cache_data
def load_comparison():
    return pd.read_csv(COMPARISON_PATH)

comparison_df = None

if os.path.exists(COMPARISON_PATH):
    try:
        comparison_df = load_comparison()
    except Exception:
        comparison_df = None

# 7. FUNGSI MEMBACA KOLOM CSV

def find_model_column(data):

    preferred = [
        "model",
        "model_name",
        "nama_model"
    ]

    for col in data.columns:
        if col.lower().strip() in preferred:
            return col

    text_columns = data.select_dtypes(
        exclude=np.number
    ).columns.tolist()

    if text_columns:
        return text_columns[0]

    return None


def find_metric_column(data, keywords):

    numeric_columns = data.select_dtypes(
        include=np.number
    ).columns.tolist()

    for keyword in keywords:
        for col in numeric_columns:
            if keyword in col.lower().replace("_", " ").replace("-", " "):
                return col

    return None


def format_metric(value):

    if pd.isna(value):
        return "-"

    value = float(value)

    if value <= 1:
        value *= 100

    return f"{value:.2f}%"


def metric_to_percent(series):

    values = pd.to_numeric(series, errors="coerce")

    if values.max() <= 1:
        return values * 100

    return values


# 8. SIDEBAR NAVIGASI

with st.sidebar:

    st.markdown(
        """
        <div style="padding: 12px 4px 22px 4px;">
            <div style="font-size:34px;">🐔</div>
            <div style="font-size:21px;font-weight:800;">
                Chicken Health AI
            </div>
            <div style="font-size:11px;color:#AFC4D5;">
                DEEP LEARNING SYSTEM
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Overview",
            "Prediksi Gambar",
            "Perbandingan Model"
        ],
        label_visibility="visible"
    )

    st.divider()

    st.markdown("**MODEL TERSEDIA**")

    for model_name, path in MODEL_PATHS.items():

        if os.path.exists(path):
            st.success(model_name)
        else:
            st.error(f"{model_name} tidak ditemukan")

    st.markdown(
        """
        <div style="padding-top:35px;font-size:11px;color:#AFC4D5;">
            Chicken Health AI<br>
            Image Classification Project<br>
            Version 1.0
        </div>
        """,
        unsafe_allow_html=True
    )

# 9. HEADER UTAMA

st.markdown(
    '<div class="main-title">Chicken Health AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="main-subtitle">'
    'Intelligent Image Classification & Model Analytics'
    '</div>',
    unsafe_allow_html=True
)

st.write("")

# 10. HALAMAN OVERVIEW

if page == "Overview":

    st.markdown(
        """
        <div class="hero">
            <div class="hero-label">ARTIFICIAL INTELLIGENCE PROJECT</div>
            <div class="hero-title">
                Chicken Health Classification
            </div>
            <div class="hero-description">
                Sistem klasifikasi citra berbasis Deep Learning
                untuk mengenali kategori kondisi ayam berdasarkan
                gambar kotoran ayam menggunakan MobileNetV2
                dan EfficientNetB0.
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-heading">System Overview</div>',
        unsafe_allow_html=True
    )

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "Deep Learning Models",
            "02",
            "MobileNetV2 & EfficientNetB0"
        )

    with col2:
        st.metric(
            "Image Input",
            "224 × 224",
            "RGB Image"
        )

    with col3:
        st.metric(
            "Classification Classes",
            len(class_names),
            "Dataset categories"
        )

    with col4:

        available_models = sum(
            os.path.exists(path)
            for path in MODEL_PATHS.values()
        )

        st.metric(
            "Available Models",
            f"{available_models}/2",
            "Trained models"
        )

    st.write("")

    # DESKRIPSI SISTEM

    st.markdown(
        '<div class="section-heading">About The System</div>',
        unsafe_allow_html=True
    )

    st.write(
        """
        Chicken Health AI merupakan aplikasi klasifikasi gambar
        yang memanfaatkan teknologi Deep Learning untuk
        mengidentifikasi kategori kondisi ayam berdasarkan citra
        kotoran ayam.

        Sistem ini menggunakan dua arsitektur Convolutional Neural
        Network, yaitu MobileNetV2 dan EfficientNetB0. Kedua model
        dilatih dan dievaluasi untuk mengetahui perbedaan performa
        dalam melakukan klasifikasi gambar.
        """
    )

    st.write("")

    # MODEL INFORMATION

    st.markdown(
        '<div class="section-heading">Deep Learning Architecture</div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    with col1:

        st.markdown(
            """
            <div class="info-card">
                <div style="font-size:30px;">⚡</div>
                <h3>MobileNetV2</h3>
                <p>
                    Arsitektur CNN yang dirancang untuk efisiensi
                    komputasi dengan pendekatan inverted residual
                    dan linear bottleneck.
                </p>
                <b style="color:#159E91;font-size:12px;">
                    EFFICIENT DEEP LEARNING
                </b>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col2:

        st.markdown(
            """
            <div class="info-card">
                <div style="font-size:30px;">🧠</div>
                <h3>EfficientNetB0</h3>
                <p>
                    Arsitektur CNN yang mengoptimalkan kedalaman,
                    lebar, dan resolusi jaringan untuk memperoleh
                    keseimbangan performa model.
                </p>
                <b style="color:#159E91;font-size:12px;">
                    COMPOUND SCALING ARCHITECTURE
                </b>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.write("")

    # ALUR KERJA

    st.markdown(
        '<div class="section-heading">System Workflow</div>',
        unsafe_allow_html=True
    )

    steps = st.columns(4)

    workflow = [
        ("01", "Image Input", "Pengguna mengunggah gambar."),
        ("02", "Preprocessing", "Gambar diubah ke ukuran 224 × 224."),
        ("03", "Model Prediction", "Model melakukan klasifikasi gambar."),
        ("04", "Result Analysis", "Sistem menampilkan hasil prediksi.")
    ]

    for col, item in zip(steps, workflow):

        with col:

            st.markdown(
                f"""
                <div class="info-card" style="min-height:145px;">
                    <div style="color:#159E91;font-size:24px;font-weight:800;">
                        {item[0]}
                    </div>
                    <h3 style="font-size:15px;">{item[1]}</h3>
                    <p>{item[2]}</p>
                </div>
                """,
                unsafe_allow_html=True
            )

    st.write("")

    # DATASET CLASSES

    st.markdown(
        '<div class="section-heading">Classification Categories</div>',
        unsafe_allow_html=True
    )

    class_cols = st.columns(min(len(class_names), 4))

    for index, name in enumerate(class_names):

        with class_cols[index % len(class_cols)]:
            st.info(f"Class {index + 1}\n\n{name}")

    # RINGKASAN MODEL

    if comparison_df is not None:

        model_column = find_model_column(comparison_df)

        f1_column = find_metric_column(
            comparison_df,
            ["f1"]
        )

        if model_column and f1_column:

            best_index = comparison_df[f1_column].idxmax()

            best_model = comparison_df.loc[
                best_index,
                model_column
            ]

            best_score = format_metric(
                comparison_df.loc[best_index, f1_column]
            )

            st.write("")

            st.markdown(
                '<div class="section-heading">Performance Highlight</div>',
                unsafe_allow_html=True
            )

            col1, col2 = st.columns(2)

            with col1:
                st.metric(
                    "Best Performing Model",
                    str(best_model)
                )

            with col2:
                st.metric(
                    "Highest F1-Score",
                    best_score
                )

    st.write("")

    st.info(
        "Pilih menu Prediksi Gambar untuk menguji model "
        "atau Perbandingan Model untuk melihat hasil evaluasi."
    )

# 11. HALAMAN PREDIKSI GAMBAR

elif page == "Prediksi Gambar":

    st.markdown(
        '<div class="section-heading">Image Classification</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Unggah gambar kotoran ayam untuk memperoleh hasil "
        "klasifikasi menggunakan model Deep Learning."
    )

    st.write("")

    col1, col2 = st.columns([1, 1])

    with col1:

        selected_model = st.selectbox(
            "Pilih Model",
            ["MobileNetV2", "EfficientNetB0"]
        )

        uploaded_file = st.file_uploader(
            "Upload gambar kotoran ayam",
            type=["jpg", "jpeg", "png"]
        )

        if uploaded_file is not None:

            image = Image.open(uploaded_file).convert("RGB")

            st.image(
                image,
                caption="Uploaded Image",
                use_container_width=True
            )

    with col2:

        st.markdown("#### Prediction Result")

        if uploaded_file is None:

            st.markdown(
                """
                <div class="info-card">
                    <div style="font-size:35px;">📷</div>
                    <h3>Image Not Selected</h3>
                    <p>
                        Silakan upload gambar untuk memulai
                        proses klasifikasi.
                    </p>
                </div>
                """,
                unsafe_allow_html=True
            )

        else:

            if st.button(
                "Analyze Image",
                type="primary",
                use_container_width=True
            ):

                model_path = MODEL_PATHS[selected_model]

                if not os.path.exists(model_path):

                    st.error(
                        f"Model tidak ditemukan: {model_path}"
                    )

                else:

                    try:

                        with st.spinner(
                            "Sedang melakukan analisis gambar..."
                        ):

                            model = load_model(model_path)

                            resized_image = image.resize(
                                (224, 224)
                            )

                            image_array = np.array(
                                resized_image,
                                dtype=np.float32
                            )

                            image_array = np.expand_dims(
                                image_array,
                                axis=0
                            )

                            predictions = model.predict(
                                image_array,
                                verbose=0
                            )

                            if predictions.shape[-1] != len(class_names):
                                raise ValueError(
                                    "Jumlah output model tidak sesuai "
                                    "dengan jumlah kelas."
                                )

                            predicted_index = int(
                                np.argmax(predictions[0])
                            )

                            predicted_class = class_names[
                                predicted_index
                            ]

                            confidence = float(
                                predictions[0][predicted_index] * 100
                            )

                            st.session_state["prediction_result"] = {
                                "model": selected_model,
                                "class": predicted_class,
                                "confidence": confidence,
                                "probabilities": predictions[0].tolist()
                            }

                    except Exception as e:

                        st.error(
                            f"Terjadi kesalahan saat prediksi: {e}"
                        )

            # MENAMPILKAN HASIL

            result = st.session_state.get("prediction_result")

            if result is not None:

                if result["model"] == selected_model:

                    st.success("Analisis berhasil dilakukan!")

                    st.metric(
                        "Predicted Class",
                        result["class"]
                    )

                    st.metric(
                        "Confidence Score",
                        f'{result["confidence"]:.2f}%'
                    )

                    st.caption(
                        f'Model: {result["model"]}'
                    )

                    st.write("")

                    st.markdown("#### Class Probability")

                    probability_df = pd.DataFrame({
                        "Class": class_names,
                        "Probability": [
                            value * 100
                            for value in result["probabilities"]
                        ]
                    })

                    fig_probability = px.bar(
                        probability_df,
                        x="Probability",
                        y="Class",
                        orientation="h",
                        text_auto=".2f",
                        color="Probability",
                        color_continuous_scale=[
                            "#B9E5DF",
                            "#159E91",
                            "#14283F"
                        ]
                    )

                    fig_probability.update_layout(
                        template="plotly_white",
                        height=350,
                        xaxis_title="Probability (%)",
                        yaxis_title="",
                        coloraxis_showscale=False
                    )

                    st.plotly_chart(
                        fig_probability,
                        use_container_width=True
                    )

                    st.caption(
                        "Confidence merupakan probabilitas keluaran "
                        "model, bukan jaminan diagnosis kesehatan ayam."
                    )

# 12. HALAMAN PERBANDINGAN MODEL

elif page == "Perbandingan Model":

    st.markdown(
        '<div class="section-heading">Model Performance Analytics</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Analisis perbandingan performa MobileNetV2 dan "
        "EfficientNetB0 berdasarkan hasil evaluasi model."
    )

    if comparison_df is None:

        st.error(
            "Data model_comparison.csv tidak ditemukan "
            "atau gagal dibaca."
        )

    else:

        model_column = find_model_column(comparison_df)

        if model_column is None:

            st.error("Kolom nama model tidak ditemukan.")

        else:

            numeric_columns = comparison_df.select_dtypes(
                include=np.number
            ).columns.tolist()

            accuracy_col = find_metric_column(
                comparison_df,
                ["accuracy", "acc"]
            )

            precision_col = find_metric_column(
                comparison_df,
                ["precision"]
            )

            recall_col = find_metric_column(
                comparison_df,
                ["recall"]
            )

            f1_col = find_metric_column(
                comparison_df,
                ["f1"]
            )

            time_col = find_metric_column(
                comparison_df,
                ["training time", "train time", "duration", "waktu"]
            )

            # KPI CARDS

            st.markdown("### Evaluation Summary")

            metric_cols = st.columns(4)

            metrics = [
                ("Accuracy", accuracy_col),
                ("Precision", precision_col),
                ("Recall", recall_col),
                ("F1-Score", f1_col)
            ]

            for col, (label, metric_col) in zip(
                metric_cols,
                metrics
            ):

                with col:

                    if metric_col:

                        best_value = comparison_df[
                            metric_col
                        ].max()

                        st.metric(
                            f"Best {label}",
                            format_metric(best_value)
                        )

                    else:

                        st.metric(
                            f"Best {label}",
                            "-"
                        )

            st.write("")

            # TABEL EVALUASI

            st.markdown("### 1. Detailed Evaluation Results")

            st.dataframe(
                comparison_df,
                use_container_width=True,
                hide_index=True
            )

            st.divider()

            # GRAFIK METRIK

            st.markdown("### 2. Model Metrics Comparison")

            metric_mapping = {}

            for label, column in metrics:

                if column:
                    metric_mapping[label] = column

            if metric_mapping:

                chart_data = comparison_df[
                    [model_column] + list(metric_mapping.values())
                ].copy()

                chart_data = chart_data.rename(
                    columns={
                        value: key
                        for key, value in metric_mapping.items()
                    }
                )

                melted = chart_data.melt(
                    id_vars=model_column,
                    var_name="Metric",
                    value_name="Score"
                )

                melted["Score"] = metric_to_percent(
                    melted["Score"]
                )

                fig_metrics = px.bar(
                    melted,
                    x="Metric",
                    y="Score",
                    color=model_column,
                    barmode="group",
                    text_auto=".2f",
                    color_discrete_sequence=[
                        "#159E91",
                        "#F0A44B"
                    ],
                    labels={
                        "Score": "Evaluation Score (%)",
                        model_column: "Model"
                    }
                )

                fig_metrics.update_layout(
                    template="plotly_white",
                    height=460,
                    yaxis_range=[0, 105],
                    legend_title="Model",
                    xaxis_title="Evaluation Metrics",
                    yaxis_title="Score (%)",
                    font=dict(
                        family="DM Sans",
                        color="#14283F"
                    ),
                    plot_bgcolor="white",
                    paper_bgcolor="white"
                )

                fig_metrics.update_traces(
                    textposition="outside"
                )

                st.plotly_chart(
                    fig_metrics,
                    use_container_width=True
                )

            else:

                st.warning(
                    "Kolom metrik evaluasi tidak ditemukan."
                )

            st.divider()

            # WAKTU TRAINING

            st.markdown("### 3. Training Time Comparison")

            if time_col:

                fig_time = px.bar(
                    comparison_df,
                    x=model_column,
                    y=time_col,
                    color=model_column,
                    text_auto=".2f",
                    color_discrete_sequence=[
                        "#159E91",
                        "#F0A44B"
                    ],
                    labels={
                        time_col: "Training Time",
                        model_column: "Model"
                    }
                )

                fig_time.update_layout(
                    template="plotly_white",
                    height=390,
                    showlegend=False,
                    xaxis_title="Model",
                    yaxis_title="Training Time"
                )

                fig_time.update_traces(
                    textposition="outside"
                )

                st.plotly_chart(
                    fig_time,
                    use_container_width=True
                )

            else:

                st.info(
                    "Kolom waktu training tidak tersedia."
                )

            st.divider()

            # MODEL TERBAIK

            st.markdown("### 4. Best Model Analysis")

            if f1_col:

                best_index = comparison_df[f1_col].idxmax()

                best_model = comparison_df.loc[
                    best_index,
                    model_column
                ]

                best_f1 = format_metric(
                    comparison_df.loc[
                        best_index,
                        f1_col
                    ]
                )

                st.markdown(
                    f"""
                    <div class="hero">
                        <div class="hero-label">
                            BEST MODEL BASED ON F1-SCORE
                        </div>
                        <div class="hero-title">
                            {best_model}
                        </div>
                        <div class="hero-description">
                            Model dengan nilai F1-Score tertinggi
                            berdasarkan data evaluasi yang tersedia.
                        </div>
                        <div style="font-size:30px;font-weight:800;
                                    color:#8ED8CE;margin-top:15px;">
                            {best_f1}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                st.write(
                    f"Berdasarkan hasil evaluasi, **{best_model}** "
                    f"memperoleh F1-Score tertinggi sebesar "
                    f"**{best_f1}**."
                )

            else:

                st.info(
                    "Kolom F1-Score tidak tersedia untuk "
                    "menentukan model terbaik."
                )

# 13. FOOTER

st.divider()

st.markdown(
    """
    <div class="footer">
        <b>CHICKEN HEALTH AI</b><br>
        Deep Learning Image Classification<br>
        MobileNetV2 & EfficientNetB0
    </div>
    """,
    unsafe_allow_html=True
)
