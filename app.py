
import matplotlib.pyplot as plt
from report_generator import generate_incident_report
from scipy.signal import welch
import streamlit as st
import numpy as np
import soundfile as sf
import joblib
import tempfile
import os
import csv
import io

from rf_analyzer.rf_detector import (
    generate_rf_signal,
    extract_rf_features
)

from acoustic_analyzer.audio_detector import (
    extract_audio_features
)

from database import (
    initialize_db,
    save_detection,
    get_history,
    clear_history
)


# ---------------- PAGE SETTINGS ----------------

st.set_page_config(
    page_title="AetherHound Security Monitor",
    page_icon="🛡️",
    layout="wide"
)


# ---------------- DATABASE INITIALIZATION ----------------

initialize_db()


def load_detection_history():
    """Convert SQLite records into dashboard dictionaries."""

    records = get_history()

    history = []

    for record in records:
        history.append({
            "ID": record[0],
            "Time": record[1],
            "Source": record[2],
            "Status": record[3],
            "Anomaly Score": record[4],
            "Main Feature": record[5]
        })

    return history


def record_event(source, result, score, features):

    if source == "RF":
        main_feature = (
            f"Peak frequency: "
            f"{features['peak_frequency']:.2f} Hz"
        )
    else:
        main_feature = (
            f"Dominant frequency: "
            f"{features['dominant_frequency']:.2f} Hz"
        )

    save_detection(
        source,
        result,
        float(score),
        main_feature
    )


# ---------------- LOAD MODELS ----------------

@st.cache_resource
def load_models():
    rf_model = joblib.load("models/rf_model.pkl")
    audio_model = joblib.load("models/acoustic_model.pkl")
    return rf_model, audio_model


rf_model, audio_model = load_models()


# ---------------- SIDEBAR ----------------

st.sidebar.title("🛡️ AetherHound")

st.sidebar.caption("Security Monitoring System")

page = st.sidebar.radio(
    "Navigation",
    [
        "Threat Monitoring",
        "RF Analysis",
        "Acoustic Analysis",
        "Detection History"
    ]
)

st.sidebar.divider()
st.sidebar.success("RF Model: Loaded")
st.sidebar.success("Acoustic Model: Loaded")
st.sidebar.success("SQLite Database: Connected")


# ---------------- THREAT MONITORING ----------------

if page == "Threat Monitoring":

    st.title("🛡️ Threat Monitoring Dashboard")

    st.caption(
        "RF and acoustic signal anomaly monitoring"
    )

    history = load_detection_history()

    total = len(history)

    suspicious = sum(
        1 for item in history
        if item["Status"] == "SUSPICIOUS"
    )

    normal = total - suspicious

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Signals Analyzed", total)
    col2.metric("Normal Signals", normal)
    col3.metric("Suspicious Signals", suspicious)

    st.divider()

    st.subheader("Signal Detection Statistics")

    st.bar_chart({
        "Status": ["Normal", "Suspicious"],
        "Count": [normal, suspicious]
    }, x="Status", y="Count")

    st.write(f"Total signals analyzed: {total}")

    st.divider()

    st.subheader("Model Status")

    col1, col2 = st.columns(2)

    with col1:
        st.success("📡 RF Anomaly Detection Model: Active")

    with col2:
        st.success("🎵 Acoustic Anomaly Detection Model: Active")

    st.divider()

    st.subheader("Recent Detection Alerts")

    if history:

        for event in history[:5]:

            if event["Status"] == "SUSPICIOUS":

                st.warning(
                    f"⚠️ {event['Source']} - SUSPICIOUS | "
                    f"{event['Time']} | "
                    f"Score: {event['Anomaly Score']}"
                )

            else:

                st.success(
                    f"✓ {event['Source']} - NORMAL | "
                    f"{event['Time']} | "
                    f"Score: {event['Anomaly Score']}"
                )

    else:

        st.info(
            "No detection records yet. "
            "Run an RF or acoustic analysis to see results here."
        )

    st.divider()

    st.subheader("About AetherHound")

    st.write("""
    AetherHound is a cybersecurity prototype designed to
    analyze RF and acoustic signals and identify unusual
    patterns using machine learning.

    Current capabilities:
    - RF signal analysis
    - Acoustic WAV file analysis
    - Isolation Forest anomaly detection
    - SQLite-based detection history
    - Security monitoring dashboard
    """)

    st.info(
        "This prototype analyzes signals when you run a test "
        "or upload a file. It does not perform continuous "
        "real-time monitoring."
    )


# ---------------- RF ANALYSIS ----------------

elif page == "RF Analysis":

    st.title("📡 RF Signal Analysis")

    st.write(
        "Generate and analyze a synthetic RF test signal."
    )

    if st.button("Generate and Analyze RF Signal"):

        signal = generate_rf_signal()

        features = extract_rf_features(signal)

        result = rf_model.predict(features)

        status = result["status"]
        score = result["anomaly_score"]

        record_event("RF", status, score, features)

        st.subheader("Detection Result")

        if status == "NORMAL":
            st.success("NORMAL SIGNAL")
        else:
            st.warning("SUSPICIOUS SIGNAL")

        st.metric("Anomaly Score", f"{score:.5f}")

        st.subheader("RF Signal Features")
        st.json(features)

        st.subheader("RF Signal Waveform")
        st.line_chart(np.abs(signal[:500]))

        st.subheader("RF Frequency Spectrum")

        frequencies, psd = welch(
            signal,
            fs=100000,
            nperseg=1024,
            return_onesided=False
        )

        order = np.argsort(frequencies)

        fig, ax = plt.subplots(figsize=(10, 4))

        ax.plot(
            frequencies[order],
            10 * np.log10(psd[order] + 1e-12)
        )

        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel("Power (dB)")
        ax.set_title("RF Power Spectral Density")
        ax.grid(True)

        st.pyplot(fig)
        plt.close(fig)

        st.success(
            "RF analysis completed and saved to SQLite database."
        )


# ---------------- ACOUSTIC ANALYSIS ----------------

elif page == "Acoustic Analysis":

    st.title("🎵 Acoustic Signal Analysis")

    st.write("Upload a WAV audio file for analysis.")

    uploaded_file = st.file_uploader(
        "Choose an audio file",
        type=["wav"]
    )

    if uploaded_file is not None:

        st.audio(
            uploaded_file.getvalue(),
            format="audio/wav"
        )

        if st.button("Analyze Audio"):

            temp_path = None

            try:

                with tempfile.NamedTemporaryFile(
                    suffix=".wav",
                    delete=False
                ) as temp_file:

                    temp_file.write(uploaded_file.getvalue())
                    temp_path = temp_file.name

                features = extract_audio_features(temp_path)

                result = audio_model.predict(features)

                status = result["status"]
                score = result["anomaly_score"]

                record_event(
                    "Acoustic",
                    status,
                    score,
                    features
                )

                st.subheader("Detection Result")

                if status == "NORMAL":
                    st.success("NORMAL AUDIO")
                else:
                    st.warning("SUSPICIOUS AUDIO")

                st.metric("Anomaly Score", f"{score:.5f}")

                st.subheader("Audio Features")
                st.json(features)

                audio_data, sample_rate = sf.read(temp_path)

                if audio_data.ndim == 2:
                    audio_data = np.mean(audio_data, axis=1)

                st.subheader("Audio Waveform")
                st.line_chart(audio_data)

                st.subheader("Acoustic Frequency Spectrum")

                frequencies, psd = welch(
                    audio_data,
                    fs=sample_rate,
                    nperseg=min(1024, len(audio_data))
                )

                fig, ax = plt.subplots(figsize=(10, 4))

                ax.plot(
                    frequencies,
                    10 * np.log10(psd + 1e-12)
                )

                ax.set_xlabel("Frequency (Hz)")
                ax.set_ylabel("Power (dB)")
                ax.set_title("Acoustic Power Spectral Density")
                ax.grid(True)

                st.pyplot(fig)
                plt.close(fig)

                st.success(
                    "Audio analysis completed and saved to SQLite database."
                )

            except Exception as error:

                st.error(f"Audio analysis failed: {error}")

            finally:

                if temp_path and os.path.exists(temp_path):
                    os.remove(temp_path)


# ---------------- DETECTION HISTORY ----------------

elif page == "Detection History":

    st.title("📋 Detection History")

    history = load_detection_history()
    st.divider()

    st.subheader("Incident Report Generator")

    if st.button("Generate PDF Incident Report"):

        try:
            report_path = generate_incident_report()

            with open(report_path, "rb") as pdf_file:
                pdf_data = pdf_file.read()

            st.download_button(
                label="Download PDF Incident Report",
                data=pdf_data,
                file_name="aetherhound_incident_report.pdf",
                mime="application/pdf"
            )

            st.success("PDF incident report generated successfully.")

        except Exception as error:
            st.error(f"Report generation failed: {error}")
    if history:

        st.write(
            "Detection records retrieved from the SQLite database."
        )

        st.dataframe(
            history,
            use_container_width=True
        )

        output = io.StringIO()

        writer = csv.DictWriter(
            output,
            fieldnames=history[0].keys()
        )

        writer.writeheader()
        writer.writerows(history)

        st.download_button(
            label="Download Detection History CSV",
            data=output.getvalue(),
            file_name="aetherhound_detection_history.csv",
            mime="text/csv"
        )

        st.divider()

        if st.button("Clear Detection History"):

            clear_history()

            st.success("All detection records deleted from the database.")

            st.rerun()

    else:

        st.info(
            "No detection history available. "
            "Run an RF or acoustic test first."
        )
