import hashlib
import subprocess
import tempfile
from pathlib import Path
from time import perf_counter

import joblib
import pandas as pd
import streamlit as st

from src.dataset import summarize_visual


OPENFACE_BIN = Path(__file__).resolve().parents[1] / "openface-local/build/bin/FeatureExtraction"
MODEL_PATH = Path(__file__).resolve().parent / "models/gradient_boosting/gradient_boosting.joblib"
MAX_UPLOAD_MB = 50


def analyze_video(video_bytes: bytes):
    """Score a video using OpenFace features and the packaged model."""
    started = perf_counter()
    if not video_bytes:
        raise ValueError("The uploaded video is empty.")
    if len(video_bytes) > MAX_UPLOAD_MB * 1024**2:
        raise ValueError(f"The video exceeds the {MAX_UPLOAD_MB} MB upload limit.")
    if not OPENFACE_BIN.is_file():
        raise ValueError("The OpenFace executable is missing.")
    if not MODEL_PATH.is_file():
        raise ValueError("The saved gradient boosting model is missing.")

    with tempfile.TemporaryDirectory() as temp_dir:
        video_path = Path(temp_dir) / "input.mp4"
        output_dir = Path(temp_dir) / "output"
        video_path.write_bytes(video_bytes)
        output_dir.mkdir()
        subprocess.run(
            [OPENFACE_BIN, "-f", video_path, "-out_dir", output_dir, "-aus"],
            cwd=OPENFACE_BIN.parent,
            check=True,
            capture_output=True,
            timeout=120,
        )
        csv_path = output_dir / "input.csv"
        if not csv_path.is_file():
            raise ValueError("OpenFace could not read the video or extract facial measurements.")
        features, quality = summarize_visual(csv_path)

    if features is None:
        raise ValueError(quality["reason"])
    if quality["successful_frames"] < 2:
        raise ValueError("At least two successfully tracked frames are needed to score this video.")

    artifact = joblib.load(MODEL_PATH)
    inputs = pd.DataFrame([features])[artifact["feature_columns"]]
    score = float(artifact["pipeline"].predict_proba(inputs)[0, 1])
    return {
        "prediction": int(score >= artifact["threshold"]),
        "score": score,
        "threshold": float(artifact["threshold"]),
        "successful_frames": quality["successful_frames"],
        "elapsed_seconds": perf_counter() - started,
        "warning": quality["reason"],
    }


st.set_page_config(page_title="Facial Video Analysis", layout="centered")
st.title("Facial Video Analysis")

uploaded_video = st.file_uploader("Upload a video", type=["mp4"], max_upload_size=MAX_UPLOAD_MB)
video_bytes = uploaded_video.getvalue() if uploaded_video is not None else None
upload_hash = hashlib.sha256(video_bytes).hexdigest() if video_bytes is not None else None
if upload_hash != st.session_state.get("upload_hash"):
    st.session_state.upload_hash = upload_hash
    st.session_state.pop("result", None)
    st.session_state.pop("error", None)

if video_bytes is not None:
    st.video(video_bytes)

analyze = st.button("Analyze video", disabled=video_bytes is None)
output = st.empty()
if analyze and video_bytes is not None:
    st.session_state.pop("result", None)
    st.session_state.pop("error", None)
    with st.spinner("Analyzing video..."):
        try:
            st.session_state.result = analyze_video(video_bytes)
        except subprocess.TimeoutExpired:
            st.session_state.error = "Analysis exceeded the 120-second limit. Try a shorter clip."
        except subprocess.CalledProcessError:
            st.session_state.error = "OpenFace could not process this video. Try a playable MP4 with a visible face."
        except OSError:
            st.session_state.error = "Could not access OpenFace or the files needed for analysis."
        except ValueError as error:
            st.session_state.error = str(error)

if st.session_state.get("error"):
    output.error(st.session_state.error)
elif result := st.session_state.get("result"):
    with output.container():
        group = "depressed" if result["prediction"] == 1 else "non-depressed"
        st.subheader("How the model grouped this clip")
        st.write(f'Based on the facial movements in this clip, the model chose the **{group}** group.')
        st.write("In the examples it learned from, **0** meant “non-depressed” and **1** meant “depressed.”")

        st.metric("Model score", f'{result["score"] * 100:.1f} of 100 points')
        st.write("Higher scores favor the group labeled “depressed.”")
        if "threshold" in result:
            position = "reached" if result["prediction"] == 1 else "fell below"
            st.write(f'This clip’s score {position} the cutoff for that group (about {result["threshold"] * 100:.1f} points).')
        st.caption("This demo has not been validated for estimating anyone’s chance of depression or how severe their symptoms are.")

        frames, elapsed = st.columns(2)
        frames.metric("Successfully tracked frames", result["successful_frames"])
        elapsed.metric("Processing time", f'{result["elapsed_seconds"]:.1f} s')
        if result["warning"]:
            st.warning(result["warning"])
