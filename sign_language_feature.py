"""
SignSpeak AI feature for VisionVerse.
Uses the same 21 MediaPipe hand landmarks, normalized wrist-relative features,
RandomForestClassifier, 70% confidence threshold and 1-second stability rule
as the original SignSpeak script.
"""

import csv
import string
import threading
import time
from pathlib import Path

import av
import cv2
import joblib
import mediapipe as mp
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from streamlit_webrtc import VideoProcessorBase, WebRtcMode, webrtc_streamer

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "sign_data.csv"
MODEL_FILE = BASE_DIR / "sign_model.pkl"

LETTERS = list(string.ascii_uppercase)
WORDS = ["HELLO", "THANK YOU", "YES", "NO", "PLEASE", "HELP"]
LABELS = LETTERS + WORDS
FEATURE_COLUMNS = [f"feature_{i}" for i in range(63)]

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils


def extract_features(hand_landmarks):
    landmarks = hand_landmarks.landmark
    wrist_x, wrist_y, wrist_z = landmarks[0].x, landmarks[0].y, landmarks[0].z
    values = []
    for point in landmarks:
        values.extend([
            point.x - wrist_x,
            point.y - wrist_y,
            point.z - wrist_z,
        ])
    features = np.asarray(values, dtype=np.float32)
    magnitude = np.linalg.norm(features)
    if magnitude > 0:
        features /= magnitude
    return features


def ensure_dataset():
    if not DATA_FILE.exists():
        with DATA_FILE.open("w", newline="", encoding="utf-8") as file:
            csv.writer(file).writerow(["label"] + FEATURE_COLUMNS)


def load_dataset():
    ensure_dataset()
    try:
        df = pd.read_csv(DATA_FILE)
    except (pd.errors.EmptyDataError, OSError):
        return pd.DataFrame(columns=["label"] + FEATURE_COLUMNS)

    if "label" not in df.columns:
        return pd.DataFrame(columns=["label"] + FEATURE_COLUMNS)

    for col in FEATURE_COLUMNS:
        if col not in df.columns:
            df[col] = np.nan
    return df[["label"] + FEATURE_COLUMNS].dropna()


def train_sign_model():
    df = load_dataset()
    if df.empty:
        return None, "No samples found. Collect sign samples first.", None

    counts = df["label"].value_counts()
    if len(counts) < 2:
        return None, "Collect samples for at least two different labels.", None
    if counts.min() < 2:
        return None, "Collect at least two samples for every label.", None

    X = df[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    y = df["label"].astype(str).to_numpy()

    model = RandomForestClassifier(
        n_estimators=150,
        random_state=42,
        class_weight="balanced",
    )
    model.fit(X, y)
    joblib.dump(model, MODEL_FILE)
    score = accuracy_score(y, model.predict(X))
    return model, f"Model trained. Training accuracy: {score * 100:.2f}%.", score


class SignSpeakVideoProcessor(VideoProcessorBase):
    def __init__(self):
        self.lock = threading.Lock()
        self.mode = "recognize"
        self.label = "A"
        self.collecting = False
        self.last_capture = 0.0
        self.samples_this_session = 0
        self.model = None
        self.prediction = "Show your hand"
        self.confidence = 0.0
        self.recognized_text = ""
        self.last_label = ""
        self.stable_start = None
        self.hands = mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7,
        )

    def set_controls(self, mode, label="A", collecting=False, model=None):
        with self.lock:
            self.mode = mode
            self.label = label
            self.collecting = collecting
            if model is not None:
                self.model = model

    def add_sample(self, label, features):
        ensure_dataset()
        with DATA_FILE.open("a", newline="", encoding="utf-8") as file:
            csv.writer(file).writerow([label] + features.tolist())
        self.samples_this_session += 1

    def recv(self, frame):
        image = frame.to_ndarray(format="bgr24")
        image = cv2.flip(image, 1)
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb)

        with self.lock:
            mode, label, collecting, model = (
                self.mode, self.label, self.collecting, self.model
            )

        prediction = "No hand detected"
        confidence = 0.0

        if results.multi_hand_landmarks:
            hand = results.multi_hand_landmarks[0]
            mp_drawing.draw_landmarks(image, hand, mp_hands.HAND_CONNECTIONS)
            features = extract_features(hand)

            if mode == "collect":
                prediction = f"Collecting: {label}" if collecting else f"Select sign: {label}"
                now = time.time()
                if collecting and now - self.last_capture >= 0.35:
                    try:
                        self.add_sample(label, features)
                        self.last_capture = now
                    except OSError:
                        prediction = "Could not save sample"
            elif model is not None:
                try:
                    probabilities = model.predict_proba([features])[0]
                    index = int(np.argmax(probabilities))
                    predicted = str(model.classes_[index])
                    confidence = float(probabilities[index])

                    if confidence >= 0.70:
                        prediction = predicted
                        now = time.time()
                        if predicted != self.last_label:
                            self.last_label = predicted
                            self.stable_start = now
                        elif self.stable_start is not None and now - self.stable_start >= 1.0:
                            with self.lock:
                                if not self.recognized_text.endswith(predicted + " "):
                                    self.recognized_text += predicted + " "
                            self.stable_start = None
                    else:
                        prediction = "Uncertain sign"
                        self.last_label = ""
                        self.stable_start = None
                except Exception:
                    prediction = "Prediction error"
            else:
                prediction = "Train model first"
        else:
            self.last_label = ""
            self.stable_start = None
            prediction = "Show your hand"

        with self.lock:
            self.prediction = prediction
            self.confidence = confidence
            recognized = self.recognized_text

        cv2.putText(image, f"Prediction: {prediction}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 255, 0), 2)
        cv2.putText(image, f"Confidence: {confidence * 100:.1f}%", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 255, 255), 2)
        cv2.putText(image, f"Text: {recognized[-45:]}", (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2)
        return av.VideoFrame.from_ndarray(image, format="bgr24")


def render_sign_language_feature():
    st.markdown("---")
    st.markdown("## 🤟 SignSpeak AI – Sign Language Recognition")
    st.caption(
        "Live hand-sign recognition using MediaPipe landmarks and the original "
        "Random Forest classification approach."
    )

    collect_tab, train_tab, recognize_tab = st.tabs(
        ["📥 Collect Training Data", "🧠 Train Model", "📷 Live Recognition"]
    )

    with collect_tab:
        st.write("Select the sign you are showing, start the webcam, then enable collection.")
        selected_label = st.selectbox("Sign label", LABELS, key="signspeak_label")
        collecting = st.toggle("Start collecting samples", key="signspeak_collect_toggle")
        st.info(
            "Keep the selected sign steady briefly. Collect varied samples for each "
            "letter or word, with different hand positions and lighting."
        )
        collect_ctx = webrtc_streamer(
            key="visionverse-signspeak-collect",
            mode=WebRtcMode.SENDRECV,
            video_processor_factory=SignSpeakVideoProcessor,
            media_stream_constraints={"video": True, "audio": False},
            async_processing=True,
        )
        if collect_ctx and collect_ctx.video_processor:
            collect_ctx.video_processor.set_controls(
                "collect", selected_label, collecting
            )
            st.metric(
                "Samples collected this session",
                collect_ctx.video_processor.samples_this_session,
            )

        df = load_dataset()
        st.write(f"Saved samples in this app session: **{len(df)}**")
        if not df.empty:
            st.dataframe(
                df["label"].value_counts().rename_axis("Sign").reset_index(name="Samples"),
                use_container_width=True,
                hide_index=True,
            )
        if DATA_FILE.exists():
            st.download_button(
                "Download collected training data",
                data=DATA_FILE.read_bytes(),
                file_name="sign_data.csv",
                mime="text/csv",
                key="signspeak_download_data",
            )

    with train_tab:
        df = load_dataset()
        if df.empty:
            st.warning("No training data yet. Collect samples first.")
        else:
            st.write(f"Total samples: **{len(df)}**")
            st.dataframe(
                df["label"].value_counts().rename_axis("Sign").reset_index(name="Samples"),
                use_container_width=True,
                hide_index=True,
            )
        if st.button("Train SignSpeak model", type="primary", key="signspeak_train"):
            with st.spinner("Training Random Forest model..."):
                model, message, _ = train_sign_model()
            if model is None:
                st.error(message)
            else:
                st.success(message)
                st.warning(
                    "This is training accuracy on the same samples used for training, "
                    "not independent test accuracy."
                )
        if MODEL_FILE.exists():
            st.success("A trained sign_model.pkl is available.")

    with recognize_tab:
        model = None
        if MODEL_FILE.exists():
            try:
                model = joblib.load(MODEL_FILE)
                st.success("SignSpeak model loaded.")
            except Exception as exc:
                st.error(f"Could not load sign_model.pkl: {exc}")
        else:
            st.warning("Train the model before starting live recognition.")

        live_ctx = webrtc_streamer(
            key="visionverse-signspeak-live",
            mode=WebRtcMode.SENDRECV,
            video_processor_factory=SignSpeakVideoProcessor,
            media_stream_constraints={"video": True, "audio": False},
            async_processing=True,
        )
        if live_ctx and live_ctx.video_processor:
            live_ctx.video_processor.set_controls("recognize", model=model)
            processor = live_ctx.video_processor
            with processor.lock:
                prediction = processor.prediction
                confidence = processor.confidence
                recognized = processor.recognized_text

            st.metric("Current sign", prediction)
            st.progress(
                min(max(float(confidence), 0.0), 1.0),
                text=f"Confidence: {confidence * 100:.1f}%",
            )
            st.text_area(
                "Recognized text (also shown on the camera frame)",
                value=recognized,
                height=90,
                key="signspeak_text_display",
            )
            clear_col, space_col = st.columns(2)
            with clear_col:
                if st.button("Clear recognized text", key="signspeak_clear"):
                    with processor.lock:
                        processor.recognized_text = ""
                    st.rerun()
            with space_col:
                if st.button("Add space", key="signspeak_space"):
                    with processor.lock:
                        processor.recognized_text += " "
                    st.rerun()

    st.caption(
        "Camera access is requested by your browser. Streamlit Community Cloud "
        "uses HTTPS; allow camera permission when prompted."
    )
