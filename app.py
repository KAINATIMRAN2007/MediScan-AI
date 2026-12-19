
import streamlit as st
import easyocr
from ultralytics import YOLO
from PIL import Image
import numpy as np
import pandas as pd
from datetime import datetime
from io import BytesIO

st.set_page_config(
    page_title="MediScan AI | Medicine Intelligence",
    page_icon="💊",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
.stApp {
    background: #0b1220;
    color: #edf4fb;
}
[data-testid="stSidebar"] {
    background: #111c2d;
    border-right: 1px solid #27364a;
}
h1,h2,h3 { color: #f1f6fc !important; }
p, label { color: #b7c5d6; }
div[data-testid="stMetric"] {
    background: #172538;
    border: 1px solid #2a4055;
    padding: 18px;
    border-radius: 14px;
}
div[data-testid="stFileUploader"] {
    background: #152338;
    border: 1px dashed #27b9aa;
    border-radius: 14px;
    padding: 15px;
}
.stButton>button {
    background: #13a99c;
    color: white;
    border: 0;
    border-radius: 10px;
    min-height: 45px;
    font-weight: 600;
}
.stButton>button:hover {
    background: #0d827b;
    color: white;
}
div[data-testid="stAlert"] {
    border-radius: 12px;
}
hr { border-color: #2a3b50; }
.small-muted {
    color: #8fa5bb;
    font-size: 13px;
}
.hero {
    background: linear-gradient(120deg,#142c40,#123c43);
    border: 1px solid #285365;
    padding: 27px;
    border-radius: 18px;
    margin-bottom: 22px;
}
.panel {
    background: #142236;
    border: 1px solid #2a3c52;
    padding: 20px;
    border-radius: 15px;
}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_models():
    model = YOLO("weights/best.pt")
    reader = easyocr.Reader(["en"], gpu=False)
    return model, reader

try:
    model, reader = load_models()
except Exception as e:
    st.error("AI models could not be loaded.")
    st.exception(e)
    st.stop()

if "history" not in st.session_state:
    st.session_state.history = []

with st.sidebar:
    st.markdown("# 💊 MediScan AI")
    st.caption("MEDICINE INTELLIGENCE PLATFORM")
    st.divider()

    page = st.radio(
        "NAVIGATION",
        ["Dashboard", "AI Scanner", "Scan History", "About"]
    )

    st.divider()
    st.markdown("### SYSTEM STATUS")
    st.success("Detection model loaded")
    st.success("OCR engine loaded")
    st.caption("YOLO + EasyOCR")

if page == "Dashboard":
    st.markdown("""
    <div class="hero">
      <h1>Medicine Intelligence Workspace</h1>
      <p>Detect medicine packaging and extract printed medicine
      information using computer vision and OCR.</p>
    </div>
    """, unsafe_allow_html=True)

    a,b,c = st.columns(3)
    a.metric("AI Engines", "02")
    b.metric("Detection", "YOLO")
    c.metric("Recognition", "EasyOCR")

    st.markdown("## Platform capabilities")
    x,y = st.columns(2)
    with x:
        st.markdown("""
        <div class="panel">
        <h3>🔎 Package Detection</h3>
        <p>Locate and visualize objects detected in uploaded
        medicine photographs.</p>
        </div>
        """, unsafe_allow_html=True)
    with y:
        st.markdown("""
        <div class="panel">
        <h3>📝 Text Recognition</h3>
        <p>Extract printed names, strengths and other visible
        information from medicine packaging.</p>
        </div>
        """, unsafe_allow_html=True)

    st.info("Open AI Scanner in the sidebar to analyze a medicine image.")

elif page == "AI Scanner":
    st.markdown("# 🔬 AI Medicine Scanner")
    st.caption("Upload a clear photograph of medicine packaging.")

    uploaded = st.file_uploader(
        "UPLOAD MEDICINE IMAGE",
        type=["jpg","jpeg","png","webp"]
    )

    if uploaded:
        image = Image.open(uploaded).convert("RGB")
        image_array = np.array(image)

        left,right = st.columns(2)

        with left:
            st.markdown("### Original image")
            st.image(image, use_container_width=True)

        with right:
            st.markdown("### Detection preview")
            st.caption("Run analysis to display detection results.")

        if st.button("🚀 ANALYZE MEDICINE", use_container_width=True):
            with st.spinner("Analyzing medicine image..."):
                try:
                    result = model.predict(
                        image_array,
                        conf=0.10,
                        verbose=False
                    )[0]

                    ocr = reader.readtext(image_array)

                    detected = len(result.boxes)
                    annotated = result.plot()[:,:,::-1].copy()

                    recognized = [
                        {"Text": text, "OCR confidence": round(float(conf)*100,2)}
                        for box,text,conf in ocr
                        if conf >= 0.30
                    ]

                    with right:
                        st.markdown("### AI detection result")
                        st.image(annotated, use_container_width=True)

                    st.divider()
                    st.markdown("## Analysis results")

                    m1,m2 = st.columns(2)
                    m1.metric("Detected regions", detected)
                    m2.metric("Readable text entries", len(recognized))

                    st.markdown("### Extracted medicine information")

                    if recognized:
                        df = pd.DataFrame(recognized)
                        st.dataframe(df, use_container_width=True)

                        text_report = (
                            "MEDISCAN AI SCAN REPORT\n"
                            f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
                            f"Detected regions: {detected}\n\n"
                            + "\n".join(
                                f"{r['Text']} - {r['OCR confidence']}%"
                                for r in recognized
                            )
                        )
                    else:
                        st.warning("No sufficiently readable text found.")
                        text_report = "No readable text detected."

                    st.session_state.history.insert(0, {
                        "Date": datetime.now().strftime("%Y-%m-%d %H:%M"),
                        "Image": uploaded.name,
                        "Detected regions": detected,
                        "Recognized entries": len(recognized)
                    })

                    st.download_button(
                        "⬇ Download Scan Report",
                        data=text_report,
                        file_name="MediScan_Scan_Report.txt",
                        mime="text/plain",
                        use_container_width=True
                    )

                    st.warning(
                        "OCR results are text readings, not verified "
                        "medicine identities. Detection boxes and OCR "
                        "confidence do not establish authenticity, "
                        "composition, safety or dosage."
                    )

                except Exception as e:
                    st.error("Analysis failed.")
                    st.exception(e)

elif page == "Scan History":
    st.markdown("# 📋 Scan History")
    if st.session_state.history:
        history = pd.DataFrame(st.session_state.history)
        st.dataframe(history, use_container_width=True)
        st.download_button(
            "Download History CSV",
            history.to_csv(index=False),
            file_name="MediScan_History.csv",
            mime="text/csv"
        )
        if st.button("Clear scan history"):
            st.session_state.history = []
            st.rerun()
    else:
        st.info("No scans have been performed in this session yet.")

elif page == "About":
    st.markdown("# About MediScan AI")
    st.markdown("""
    MediScan AI is a computer-vision prototype combining:

    - **YOLO:** General object detection using a trained model.
    - **EasyOCR:** Printed text extraction from medicine images.
    - **Streamlit:** Interactive application interface.

    ### Important limitations

    The current detector uses one general class named `drug-name`.
    It does not distinguish individual medicine types.

    OCR extracts visible text but cannot verify the identity,
    authenticity, ingredients or safety of a medicine.
    Always verify medicines with a qualified pharmacist.
    """)

st.divider()
st.caption("MEDISCAN AI • AI-POWERED MEDICINE IMAGE ANALYSIS • PROTOTYPE")
