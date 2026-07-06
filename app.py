from __future__ import annotations

from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

from predict import InferenceSummary, analyze_image_array, annotate_image, find_default_model_path, load_model, validate_path


PROJECT_ROOT = Path(__file__).resolve().parent


def get_default_model_path() -> str:
    try:
        return str(find_default_model_path())
    except FileNotFoundError:
        return str(PROJECT_ROOT / "runs" / "detect" / "train" / "weights" / "best.pt")


def configure_page() -> None:
    st.set_page_config(
        page_title="Blood Cell Detection and Analysis",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.markdown(
        """
        <style>
            :root {
                --app-bg: #f5f9fc;
                --card-bg: rgba(255, 255, 255, 0.97);
                --card-border: rgba(34, 99, 197, 0.12);
                --soft-blue: #2f6fed;
                --soft-blue-dark: #174ea6;
                --text-primary: #142033;
                --text-secondary: #5d6c84;
                --shadow-soft: 0 10px 32px rgba(18, 45, 89, 0.08);
                --surface-muted: #f7fbff;
            }
            .stApp {
                background:
                    radial-gradient(circle at top right, rgba(47, 111, 237, 0.08), transparent 26%),
                    radial-gradient(circle at top left, rgba(123, 191, 255, 0.12), transparent 24%),
                    linear-gradient(180deg, #fcfeff 0%, var(--app-bg) 100%);
                color: var(--text-primary);
            }
            .stApp,
            .stApp p,
            .stApp label,
            .stApp span,
            .stApp div {
                color: var(--text-primary);
            }
            header[data-testid="stHeader"] {
                background: rgba(255, 255, 255, 0.72);
                backdrop-filter: blur(10px);
                border-bottom: 1px solid rgba(34, 99, 197, 0.08);
            }
            [data-testid="stToolbar"],
            [data-testid="stDecoration"],
            #MainMenu {
                visibility: hidden;
            }
            [data-testid="stAppViewContainer"] {
                background: transparent;
            }
            [data-testid="stMainBlockContainer"] {
                padding-top: 2.25rem;
                padding-bottom: 2.5rem;
                max-width: 1240px;
            }
            .hero-card {
                padding: 1.15rem 1.25rem;
                border-radius: 12px;
                background: linear-gradient(180deg, rgba(255, 255, 255, 0.98), rgba(246, 250, 255, 0.98));
                border: 1px solid var(--card-border);
                box-shadow: var(--shadow-soft);
                margin-bottom: 1rem;
            }
            .hero-title {
                font-size: 1.8rem;
                font-weight: 700;
                letter-spacing: -0.03em;
                color: var(--text-primary);
                margin: 0 0 0.15rem 0;
            }
            .hero-copy {
                font-size: 0.98rem;
                color: var(--text-secondary);
                margin: 0;
                line-height: 1.45;
            }
            .section-label {
                font-size: 0.88rem;
                text-transform: uppercase;
                letter-spacing: 0.08em;
                color: var(--soft-blue-dark);
                font-weight: 700;
                margin-bottom: 0.25rem;
            }
            .subtle-copy {
                color: var(--text-secondary);
                font-size: 0.96rem;
                margin-bottom: 0.8rem;
            }
            [data-testid="stSidebar"] {
                background: linear-gradient(180deg, #ffffff 0%, #f7fbff 100%);
                border-right: 1px solid rgba(34, 99, 197, 0.08);
            }
            section[data-testid="stSidebar"] > div {
                background: transparent;
            }
            [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
            [data-testid="stSidebar"] label,
            [data-testid="stSidebar"] .st-bd,
            [data-testid="stSidebar"] div,
            [data-testid="stSidebar"] span {
                color: var(--text-primary);
            }
            [data-testid="stSidebar"] h2,
            [data-testid="stSidebar"] h3 {
                color: var(--text-primary);
                font-weight: 700;
            }
            [data-testid="stMetric"] {
                background: var(--card-bg);
                border: 1px solid var(--card-border);
                border-radius: 12px;
                padding: 0.95rem 1rem 0.85rem 1rem;
                box-shadow: var(--shadow-soft);
                min-height: 110px;
            }
            [data-testid="stMetricLabel"] {
                color: var(--text-secondary);
                font-weight: 600;
            }
            [data-testid="stMetricValue"] {
                color: var(--text-primary);
                font-weight: 700;
                letter-spacing: -0.03em;
            }
            .panel-title {
                font-size: 1.05rem;
                font-weight: 700;
                color: var(--text-primary);
                margin: 0 0 0.2rem 0;
                letter-spacing: -0.02em;
            }
            .panel-copy {
                color: var(--text-secondary);
                font-size: 0.93rem;
                margin: 0 0 1rem 0;
                line-height: 1.5;
            }
            [data-testid="stFileUploader"] section {
                background: #ffffff;
                border: 1px solid var(--card-border);
                border-radius: 12px;
                box-shadow: var(--shadow-soft);
                padding: 0.4rem;
            }
            [data-testid="stFileUploader"] section:hover {
                border-color: rgba(47, 111, 237, 0.28);
            }
            [data-testid="stFileUploader"] small,
            [data-testid="stFileUploader"] span,
            [data-testid="stFileUploader"] div {
                color: var(--text-secondary);
            }
            [data-testid="stFileUploaderDropzone"] {
                background: linear-gradient(180deg, #ffffff 0%, var(--surface-muted) 100%);
                border: 1px dashed rgba(47, 111, 237, 0.18);
                border-radius: 12px;
            }
            [data-testid="stFileUploaderDropzone"] button {
                background: #ffffff;
                color: var(--soft-blue-dark);
                border: 1px solid rgba(47, 111, 237, 0.14);
                border-radius: 12px;
                box-shadow: 0 6px 18px rgba(24, 60, 117, 0.08);
                font-weight: 600;
            }
            [data-testid="stTextInput"] input {
                background: #ffffff;
                color: var(--text-primary);
                border: 1px solid rgba(34, 99, 197, 0.14);
                border-radius: 12px;
            }
            [data-baseweb="input"] {
                background: #ffffff !important;
                border-radius: 12px !important;
                border: 1px solid rgba(34, 99, 197, 0.14) !important;
                box-shadow: none !important;
            }
            [data-baseweb="input"] input {
                color: var(--text-primary) !important;
                background: #ffffff !important;
            }
            [data-baseweb="slider"] > div > div {
                background: rgba(47, 111, 237, 0.16);
            }
            [data-baseweb="slider"] [role="slider"] {
                background: var(--soft-blue);
                border-color: var(--soft-blue);
                box-shadow: 0 0 0 4px rgba(47, 111, 237, 0.12);
            }
            [data-testid="stVerticalBlockBorderWrapper"] {
                background: var(--card-bg);
                border: 1px solid var(--card-border);
                border-radius: 12px;
                box-shadow: var(--shadow-soft);
                padding: 0.35rem;
            }
            [data-testid="stImage"] img {
                border-radius: 12px;
            }
            .stDownloadButton > button {
                border-radius: 12px;
                border: 1px solid rgba(47, 111, 237, 0.2);
                background: linear-gradient(180deg, #3f86ff 0%, #2f6fed 100%);
                color: #ffffff;
                font-weight: 600;
                box-shadow: 0 10px 24px rgba(47, 111, 237, 0.24);
                padding-top: 0.72rem;
                padding-bottom: 0.72rem;
            }
            .stDownloadButton > button:hover {
                border-color: rgba(47, 111, 237, 0.3);
                color: #ffffff;
                background: linear-gradient(180deg, #4a91ff 0%, #3274f0 100%);
            }
            .stAlert {
                border-radius: 12px;
                border: 1px solid rgba(34, 99, 197, 0.1);
                background: linear-gradient(180deg, #f4f9ff 0%, #edf5ff 100%);
                color: var(--text-primary);
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner=False)
def get_model(model_path: str):
    # keep the model loaded
    return load_model(validate_path(Path(model_path), "Model weights"))


def render_sidebar() -> tuple[float, str]:
    st.sidebar.header("Inference Settings")
    confidence_threshold = st.sidebar.slider(
        "Confidence Threshold",
        min_value=0.1,
        max_value=0.9,
        value=0.5,
        step=0.05,
        help="Lower values return more detections; higher values are stricter.",
    )
    model_path = st.sidebar.text_input(
        "Model Path",
        value=get_default_model_path(),
        help="Path to the trained Ultralytics YOLO weights file.",
    )
    st.sidebar.caption("The app loads the model lazily and reuses cached weights when the path stays the same.")
    return confidence_threshold, model_path


def render_header() -> None:
    st.markdown(
        """
        <div class="hero-card">
            <div class="hero-title">Blood Cell Detection &amp; Analysis</div>
            <p class="hero-copy">AI-powered blood smear analysis using YOLOv8</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def read_uploaded_image(uploaded_file) -> np.ndarray:
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("The uploaded file could not be decoded as an image.")
    return image


def convert_bgr_to_rgb(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def render_metrics(summary: InferenceSummary) -> None:
    rbc_count = summary.counts.get("RBC", 0)
    wbc_count = summary.counts.get("WBC", 0)
    platelet_count = summary.counts.get("Platelets", 0)

    metric_columns = st.columns(3)
    metric_columns[0].metric("RBC Count", rbc_count)
    metric_columns[1].metric("WBC Count", wbc_count)
    metric_columns[2].metric("Platelet Count", platelet_count)

    secondary_columns = st.columns(3)
    secondary_columns[0].metric("Total Cells", summary.total_cells)
    secondary_columns[1].metric("Average Confidence", f"{summary.average_confidence:.2%}")
    secondary_columns[2].metric("Inference Time", f"{summary.inference_time_ms:.1f} ms")


def build_download_bytes(image_rgb: np.ndarray) -> bytes:
    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    success, encoded = cv2.imencode(".png", image_bgr)
    if not success:
        raise ValueError("Failed to encode annotated image for download.")
    return BytesIO(encoded.tobytes()).getvalue()


configure_page()
confidence_threshold, model_path = render_sidebar()
render_header()

st.markdown('<div class="section-label">Case Review</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtle-copy">Load a smear image, review the original scan, and inspect the model-annotated output in parallel.</div>',
    unsafe_allow_html=True,
)

uploaded_file = st.file_uploader(
    "Upload blood smear image",
    type=["jpg", "jpeg", "png", "bmp", "tif", "tiff"],
)

if uploaded_file is not None:
    uploaded_image = read_uploaded_image(uploaded_file)
else:
    uploaded_image = None

if uploaded_file is None:
    image_columns = st.columns(2, gap="large")
    with image_columns[0]:
        with st.container(border=True):
            st.markdown('<div class="panel-title">Uploaded Image</div>', unsafe_allow_html=True)
            st.markdown(
                '<div class="panel-copy">Upload a supported blood smear image to start analysis.</div>',
                unsafe_allow_html=True,
            )
            st.info("Awaiting image upload.")
    with image_columns[1]:
        with st.container(border=True):
            st.markdown('<div class="panel-title">Annotated Result</div>', unsafe_allow_html=True)
            st.markdown(
                '<div class="panel-copy">Model detections will appear here after inference completes.</div>',
                unsafe_allow_html=True,
            )
            st.info("No inference results yet.")
else:
    try:
        with st.spinner("Running blood cell detection..."):
            model = get_model(model_path.strip())
            summary, source_image = analyze_image_array(
                model=model,
                image=uploaded_image,
                confidence=confidence_threshold,
            )
            annotated_image = annotate_image(source_image, summary.detections, line_width=2)
            annotated_rgb = convert_bgr_to_rgb(annotated_image)
    except Exception as error:
        st.error(f"Inference failed: {error}")
    else:
        image_columns = st.columns(2, gap="large")
        with image_columns[0]:
            with st.container(border=True):
                st.markdown('<div class="panel-title">Uploaded Image</div>', unsafe_allow_html=True)
                st.markdown(
                    '<div class="panel-copy">Original smear sample provided for biomedical review.</div>',
                    unsafe_allow_html=True,
                )
                st.image(
                    convert_bgr_to_rgb(uploaded_image),
                    caption="Original Uploaded Image",
                    use_container_width=True,
                )

        with image_columns[1]:
            with st.container(border=True):
                st.markdown('<div class="panel-title">Annotated Result</div>', unsafe_allow_html=True)
                st.markdown(
                    '<div class="panel-copy">Detected cells with YOLO-generated bounding boxes and confidence labels.</div>',
                    unsafe_allow_html=True,
                )
                st.image(
                    annotated_rgb,
                    caption="Annotated Detection Output",
                    use_container_width=True,
                )

        st.markdown('<div class="section-label">Cell Statistics</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="subtle-copy">Key detection metrics for the current uploaded sample.</div>',
            unsafe_allow_html=True,
        )
        render_metrics(summary)

        download_name = f"{Path(uploaded_file.name).stem}_annotated.png"
        st.download_button(
            label="Download Annotated Image",
            data=build_download_bytes(annotated_rgb),
            file_name=download_name,
            mime="image/png",
            use_container_width=True,
        )
