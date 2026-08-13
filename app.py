import os
import json
import tempfile
import time

import cv2
import numpy as np
import streamlit as st
from PIL import Image
from dotenv import load_dotenv

from detector import PPEDetector
from compliance import evaluate_frame, summarize
from video_processor import process_video, draw_person, draw_overlay
from utils import save_json

load_dotenv()

MODEL_PATH = os.getenv("MODEL_PATH", "models/ppe.pt")
DEFAULT_CONF = float(os.getenv("DEFAULT_CONFIDENCE", "0.50"))
DEFAULT_FRAME_SKIP = int(os.getenv("FRAME_SKIP", "2"))

st.set_page_config(page_title="AI PPE Compliance Monitor", layout="wide")

st.title("AI PPE Compliance Monitor")
st.caption("Real-Time Workplace Safety Detection")


@st.cache_resource
def load_detector(model_path):
    return PPEDetector(model_path)


with st.sidebar:
    st.header("Input")
    input_type = st.radio("Choose input type", ["Image", "Video"])
    conf_threshold = st.slider("Confidence Threshold", 0.05, 0.95, DEFAULT_CONF, 0.05)
    if input_type == "Video":
        frame_skip = st.number_input("Frame skip (process every Nth frame)", 1, 10, DEFAULT_FRAME_SKIP)
    st.markdown("---")
    st.caption(f"Model: `{MODEL_PATH}`")

try:
    detector = load_detector(MODEL_PATH)
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()


def render_stats(stats):
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("People Detected", stats["total_people"])
    c2.metric("Compliant", stats["compliant"])
    c3.metric("Violations", stats["violations"])
    c4.metric("Unknown", stats["unknown"])

    v1, v2 = st.columns(2)
    v1.metric("No Hardhat", stats["no_hardhat_violations"])
    v2.metric("No Safety Vest", stats["no_vest_violations"])


def render_events(events):
    st.subheader("Violation Events")
    if not events:
        st.info("No violations recorded.")
        return
    for ev in events:
        conf_txt = f"{int(ev['confidence'] * 100)}%" if ev.get("confidence") is not None else "n/a"
        st.write(f"⚠️ Person #{ev['person_id']:02d} — {ev['violation']} (confidence {conf_txt}) — {ev['timestamp']}")


def render_people_detail(people_results):
    if not people_results:
        return
    st.subheader("Per-Person Detail")
    for p in people_results:
        conf = p.get("overall_conf")
        conf_txt = f"{int(conf * 100)}%" if conf is not None else "n/a"
        status = p["status"]
        icon = "✅" if status == "COMPLIANT" else ("⚠️" if status != "UNKNOWN" else "❔")

        with st.container(border=True):
            st.markdown(f"**{icon} Person #{p['person_id']:02d} — {status.replace('_', ' ')}**")
            c1, c2, c3, c4 = st.columns(4)
            c1.write(f"Wearing Helmet: **{p['has_hardhat']}**")
            c2.write(f"Wearing Vest: **{p['has_vest']}**")
            c3.write(f"Violations: **{1 if status in ('NO_HARDHAT','NO_SAFETY_VEST') else (2 if status=='PPE_VIOLATION' else 0)}**")
            c4.write(f"Confidence: **{conf_txt}**")


if input_type == "Image":
    uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
    if uploaded:
        image = Image.open(uploaded).convert("RGB")
        frame = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)

        with st.spinner("Running detection..."):
            detections = detector.detect(frame, conf_threshold=conf_threshold)
            people_results, events = evaluate_frame(detections)
            stats = summarize(people_results)

        for person in people_results:
            draw_person(frame, person)

        result_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        col1, col2 = st.columns([2, 1])
        with col1:
            st.image(result_rgb, caption="Detection Result", use_column_width=True)
        with col2:
            render_stats(stats)

        render_people_detail(people_results)
        render_events(events)

        result_json = {
            "stats": stats,
            "people": people_results,
            "events": events,
        }
        st.download_button(
            "Download JSON Result",
            data=json.dumps(result_json, indent=2),
            file_name="ppe_result.json",
            mime="application/json",
        )

elif input_type == "Video":
    uploaded = st.file_uploader("Upload a video", type=["mp4", "avi", "mov"])
    if uploaded:
        with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded.name)[1]) as tmp_in:
            tmp_in.write(uploaded.read())
            input_path = tmp_in.name

        output_path = input_path + "_out.mp4"

        progress_bar = st.progress(0.0)
        status_text = st.empty()

        def progress_cb(pct):
            progress_bar.progress(pct)
            status_text.text(f"Processing... {int(pct * 100)}%")

        with st.spinner("Processing video..."):
            result = process_video(
                detector, input_path, output_path,
                conf_threshold=conf_threshold,
                frame_skip=frame_skip,
                progress_cb=progress_cb,
            )

        status_text.text("Done.")
        progress_bar.progress(1.0)

        col1, col2 = st.columns([2, 1])
        with col1:
            st.video(output_path)
            with open(output_path, "rb") as vf:
                st.download_button(
                    "Download Processed Video",
                    data=vf.read(),
                    file_name="ppe_result.mp4",
                    mime="video/mp4",
                )
        with col2:
            render_stats(result["final_stats"])
            st.caption(
                f"Processed {result['frames_processed']} of {result['frames_total']} frames "
                f"in {result['elapsed_seconds']}s"
            )

        st.caption("Per-person detail below is from the last processed frame.")
        render_people_detail(result["last_people_results"])
        render_events(result["events"])

        result_json = {
            "stats": result["final_stats"],
            "events": result["events"],
            "frames_total": result["frames_total"],
            "frames_processed": result["frames_processed"],
        }
        st.download_button(
            "Download JSON Result",
            data=json.dumps(result_json, indent=2),
            file_name="ppe_video_result.json",
            mime="application/json",
        )

        try:
            os.remove(input_path)
        except OSError:
            pass

st.markdown("---")
st.caption(
    "This is a demo system using a pretrained YOLO model. Detections are not 100% accurate. "
    "Uncertain associations are marked UNKNOWN rather than a false violation."
)





# Made by Nawaf Rayhan
