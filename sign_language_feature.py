"""
SignSpeak AI feature for VisionVerse.
Uses the same 21 MediaPipe hand landmarks, normalized wrist-relative features,
RandomForestClassifier, 70% confidence threshold and 1-second stability rule
as the original SignSpeak script.
"""

import csv
import os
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


def get_rtc_configuration():
    """
    WebRTC needs STUN/TURN servers to connect the browser camera to the app
    running on Streamlit Cloud. STUN alone often fails behind home/college
    Wi-Fi or mobile networks, so a TURN server is used when available.

    Optional (recommended): add these in Streamlit Cloud -> App settings -> Secrets
        TWILIO_ACCOUNT_SID = "ACxxxxxxxx"
        TWILIO_AUTH_TOKEN = "xxxxxxxx"
    """
    ice_servers = [
        {"urls": ["stun:stun.l.google.com:19302"]},
        {"urls": ["stun:stun1.l.google.com:19302"]},
        {"urls": ["stun:stun.cloudflare.com:3478"]},
    ]
    try:
        sid = st.secrets.get("TWILIO_ACCOUNT_SID")
        token = st.secrets.get("TWILIO_AUTH_TOKEN")
        if sid and token:
            from twilio.rest import Client
            twilio_tokens = Client(sid, token).tokens.create()
            ice_servers = twilio_tokens.ice_servers
    except Exception:
        pass  # fall back to STUN only
    return {"iceServers": ice_servers}


def _auto_refresh(func):
    """Redraw every second when this Streamlit version supports fragments (>=1.37)."""
    fragment = getattr(st, "fragment", None)
    if fragment is None:
        return func
    try:
        return fragment(run_every=1.0)(func)
    except TypeError:
        return func


@_auto_refresh
def live_status_panel(ctx, show_text_controls=False):
    """
    Streamlit only reruns when you click something, so values coming from the
    video thread (prediction, sample count, recognized text) never refreshed.
    This fragment re-draws just this small panel every second.
    """
    if not ctx or not ctx.state.playing or not ctx.video_processor:
        st.caption("Start the webcam above (click START) to see live results.")
        return

    processor = ctx.video_processor
    with processor.lock:
        prediction = processor.prediction
        confidence = processor.confidence
        recognized = processor.recognized_text

    if not show_text_controls:
        st.metric("Samples collected this session", processor.samples_this_session)
        st.caption(f"Camera status: {prediction}")
        return

    st.metric("Current sign", prediction)
    st.progress(
        min(max(float(confidence), 0.0), 1.0),
        text=f"Confidence: {confidence * 100:.1f}%",
    )
    st.text_area("Recognized text", value=recognized, height=90)
    clear_col, space_col = st.columns(2)
    with clear_col:
        if st.button("Clear recognized text", key="signspeak_clear"):
            with processor.lock:
                processor.recognized_text = ""
    with space_col:
        if st.button("Add space", key="signspeak_space"):
            with processor.lock:
                processor.recognized_text += " "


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
        image = self.process_bgr(image)
        return av.VideoFrame.from_ndarray(image, format="bgr24")

    def process_bgr(self, image):
        """Same logic as the original PyCharm script, one BGR frame in, annotated frame out."""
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
        return image


def _render_webrtc_mode():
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
            rtc_configuration=get_rtc_configuration(),
            media_stream_constraints={"video": True, "audio": False},
            async_processing=True,
        )
        if collect_ctx and collect_ctx.video_processor:
            collect_ctx.video_processor.set_controls(
                "collect", selected_label, collecting
            )
        live_status_panel(collect_ctx, show_text_controls=False)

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
        _render_train_ui("signspeak_train")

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
            rtc_configuration=get_rtc_configuration(),
            media_stream_constraints={"video": True, "audio": False},
            async_processing=True,
        )
        if live_ctx and live_ctx.video_processor:
            live_ctx.video_processor.set_controls("recognize", model=model)
        live_status_panel(live_ctx, show_text_controls=True)

    st.caption(
        "Camera access is requested by your browser. Streamlit Community Cloud "
        "uses HTTPS; allow camera permission when prompted."
    )


# ==========================================================
# SHARED TRAINING UI
# ==========================================================
def _render_train_ui(button_key):
    df = load_dataset()
    if df.empty:
        st.warning("No training data yet. Collect samples first.")
    else:
        st.write(f"Total samples: **{len(df)}**")
        st.dataframe(
            df["label"].value_counts().rename_axis("Sign").reset_index(name="Samples"),
            hide_index=True,
        )
    if st.button("Train SignSpeak model", type="primary", key=button_key):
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


# ==========================================================
# LOCAL CAMERA MODE (same approach as the PyCharm script)
# Works when the app runs on the same computer as the webcam:
#     streamlit run streamlit_app.py
# ==========================================================
def _open_local_camera():
    cam = cv2.VideoCapture(0)
    if not cam.isOpened() and os.name == "nt":
        cam.release()
        cam = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    return cam


def local_camera_available(force_check=False):
    if force_check or "signspeak_local_cam_ok" not in st.session_state:
        cam = _open_local_camera()
        st.session_state["signspeak_local_cam_ok"] = bool(cam.isOpened())
        cam.release()
    return st.session_state["signspeak_local_cam_ok"]


def _local_processor():
    if "signspeak_local_proc" not in st.session_state:
        st.session_state["signspeak_local_proc"] = SignSpeakVideoProcessor()
    return st.session_state["signspeak_local_proc"]


def _set_local_state(value):
    st.session_state["signspeak_local_state"] = value


def _local_add_space():
    proc = _local_processor()
    with proc.lock:
        proc.recognized_text += " "


def _local_clear_text():
    proc = _local_processor()
    with proc.lock:
        proc.recognized_text = ""


def _run_local_loop(mode, label, target, frame_slot, status_slot, text_slot=None):
    proc = _local_processor()
    cam = _open_local_camera()
    if not cam.isOpened():
        _set_local_state(None)
        status_slot.error(
            "Could not open the webcam. Close other apps or browser tabs that are "
            "using the camera and try again."
        )
        return

    model = None
    if mode == "recognize":
        try:
            model = joblib.load(MODEL_FILE)
        except Exception as exc:
            _set_local_state(None)
            cam.release()
            status_slot.error(f"Could not load sign_model.pkl: {exc}")
            return

    proc.set_controls(mode, label or "A", collecting=(mode == "collect"), model=model)
    start_count = proc.samples_this_session
    try:
        while st.session_state.get("signspeak_local_state") == mode:
            ok, frame = cam.read()
            if not ok:
                status_slot.error("Could not read the webcam.")
                break
            annotated = proc.process_bgr(frame)
            frame_slot.image(annotated, channels="BGR")

            if mode == "collect":
                got = proc.samples_this_session - start_count
                status_slot.info(f"Collecting sign **{label}**: {got} / {target} samples")
                if got >= target:
                    _set_local_state(None)
                    status_slot.success(f"Done. Saved {got} samples for {label}.")
                    break
            else:
                with proc.lock:
                    prediction, confidence, recognized = (
                        proc.prediction, proc.confidence, proc.recognized_text
                    )
                status_slot.markdown(
                    f"**Current sign:** {prediction} &nbsp;|&nbsp; "
                    f"**Confidence:** {confidence * 100:.1f}%"
                )
                if text_slot is not None:
                    text_slot.code(recognized or " ", language=None)
            time.sleep(0.01)
    finally:
        cam.release()


def _render_local_mode():
    st.caption(
        "Local camera mode reads your webcam directly from Python, exactly like the "
        "original PyCharm script. Run the app on your own computer with "
        "`streamlit run streamlit_app.py`."
    )
    collect_tab, train_tab, live_tab = st.tabs(
        ["📥 Collect Training Data", "🧠 Train Model", "📷 Live Recognition"]
    )
    state = st.session_state.get("signspeak_local_state")

    with collect_tab:
        label = st.selectbox("Sign label", LABELS, key="signspeak_local_label")
        target = st.slider(
            "Samples to capture", 20, 300, 80, 10, key="signspeak_local_target"
        )
        st.info(
            "Click Start, show the sign steadily and move your hand slightly. "
            "It stops by itself when the target is reached. Collect every sign "
            "you want to recognise, then train."
        )
        b1, b2 = st.columns(2)
        b1.button("▶ Start collecting", type="primary", key="signspeak_local_start_c",
                  on_click=_set_local_state, args=("collect",))
        b2.button("⏹ Stop", key="signspeak_local_stop_c",
                  on_click=_set_local_state, args=(None,))
        c_frame = st.empty()
        c_status = st.empty()
        df = load_dataset()
        st.write(f"Saved samples: **{len(df)}**")
        if not df.empty:
            st.dataframe(
                df["label"].value_counts().rename_axis("Sign").reset_index(name="Samples"),
                hide_index=True,
            )
        if DATA_FILE.exists():
            st.download_button(
                "Download collected training data",
                data=DATA_FILE.read_bytes(),
                file_name="sign_data.csv",
                mime="text/csv",
                key="signspeak_local_download",
            )
        if state == "collect":
            _run_local_loop("collect", label, target, c_frame, c_status)

    with train_tab:
        _render_train_ui("signspeak_train_local")

    with live_tab:
        if not MODEL_FILE.exists():
            st.warning("Train the model first (Train Model tab).")
        l1, l2, l3, l4 = st.columns(4)
        l1.button("▶ Start recognition", type="primary", key="signspeak_local_start_l",
                  on_click=_set_local_state, args=("recognize",))
        l2.button("⏹ Stop", key="signspeak_local_stop_l",
                  on_click=_set_local_state, args=(None,))
        l3.button("Add space", key="signspeak_local_space", on_click=_local_add_space)
        l4.button("Clear text", key="signspeak_local_clear", on_click=_local_clear_text)
        l_frame = st.empty()
        l_status = st.empty()
        st.caption("Recognized text")
        l_text = st.empty()
        with _local_processor().lock:
            l_text.code(_local_processor().recognized_text or " ", language=None)
        if state == "recognize" and MODEL_FILE.exists():
            _run_local_loop("recognize", None, None, l_frame, l_status, l_text)


# ==========================================================
# ENTRY POINT
# ==========================================================
def render_sign_language_feature():
    st.markdown("---")
    st.markdown("## 🤟 SignSpeak AI – Sign Language Recognition")
    st.caption(
        "Live hand-sign recognition using MediaPipe landmarks and the original "
        "Random Forest classification approach."
    )

    local_opt = "💻 Local camera (same as PyCharm – app running on your own computer)"
    web_opt = "🌐 Browser camera (WebRTC – for the hosted app)"
    cam_ok = local_camera_available()

    mode = st.radio(
        "Camera mode",
        [local_opt, web_opt],
        index=0 if cam_ok else 1,
        key="signspeak_camera_mode",
        horizontal=True,
    )

    if mode == local_opt:
        if not cam_ok:
            st.warning(
                "No webcam was found on the computer running this app. That is "
                "expected on Streamlit Cloud (the server has no camera). Use "
                "'Browser camera' there, or run the app locally."
            )
            if st.button("Re-check camera", key="signspeak_recheck"):
                local_camera_available(force_check=True)
                st.rerun()
        else:
            _render_local_mode()
    else:
        _render_webrtc_mode()
