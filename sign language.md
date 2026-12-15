import cv2
import mediapipe as mp
import numpy as np
import csv
import os
import joblib
import time
import string

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Optional voice output
try:
    import pyttsx3
    engine = pyttsx3.init()
except Exception:
    engine = None


# ==========================================
# PROJECT SETTINGS
# ==========================================

DATA_FILE = "sign_data.csv"
MODEL_FILE = "sign_model.pkl"

LETTERS = list(string.ascii_uppercase)

WORDS = [
    "HELLO",
    "THANK YOU",
    "YES",
    "NO",
    "PLEASE",
    "HELP"
]

LABELS = LETTERS + WORDS

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)


# ==========================================
# FEATURE EXTRACTION
# ==========================================

def extract_features(hand_landmarks):
    """
    Extract 21 hand landmarks and normalize
    them relative to the wrist position.
    """

    landmarks = hand_landmarks.landmark

    wrist_x = landmarks[0].x
    wrist_y = landmarks[0].y
    wrist_z = landmarks[0].z

    features = []

    for landmark in landmarks:
        features.extend([
            landmark.x - wrist_x,
            landmark.y - wrist_y,
            landmark.z - wrist_z
        ])

    features = np.array(features, dtype=np.float32)

    # Normalize feature scale
    magnitude = np.linalg.norm(features)

    if magnitude > 0:
        features = features / magnitude

    return features


# ==========================================
# DATA COLLECTION
# ==========================================

def collect_data():
    print("\n========== DATA COLLECTION ==========")
    print("Press A-Z to collect alphabet signs.")
    print("Press 1-6 to collect common word signs.")
    print("Press Q to stop collection.")

    print("\nWord key mapping:")

    for i, word in enumerate(WORDS):
        print(f"{i + 1} = {word}")

    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        print("ERROR: Webcam could not be opened.")
        return

    if not os.path.exists(DATA_FILE):
        with open(DATA_FILE, "w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(
                ["label"] + [f"feature_{i}" for i in range(63)]
            )

    last_capture = 0
    capture_delay = 0.35

    while True:
        success, frame = camera.read()

        if not success:
            print("Could not read webcam.")
            break

        frame = cv2.flip(frame, 1)

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb_frame)

        current_label = "No hand detected"

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS
                )

                current_label = "Hand detected - Select label"

        cv2.putText(
            frame,
            "A-Z: Alphabet | 1-6: Words | Q: Quit",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            current_label,
            (10, 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )

        cv2.imshow("SignSpeak AI - Data Collection", frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        label = None

        if ord("a") <= key <= ord("z"):
            label = chr(key).upper()

        elif ord("1") <= key <= ord("6"):
            index = key - ord("1")
            label = WORDS[index]

        if label and results.multi_hand_landmarks:
            current_time = time.time()

            if current_time - last_capture >= capture_delay:
                features = extract_features(
                    results.multi_hand_landmarks[0]
                )

                with open(DATA_FILE, "a", newline="") as file:
                    writer = csv.writer(file)
                    writer.writerow([label] + features.tolist())

                print("Saved sample:", label)

                last_capture = current_time

    camera.release()
    cv2.destroyAllWindows()


# ==========================================
# MODEL TRAINING
# ==========================================

def train_model():

    print("\n========== MODEL TRAINING ==========")

    if not os.path.exists(DATA_FILE):
        print("Dataset not found. Collect data first.")
        return

    X = []
    y = []

    with open(DATA_FILE, "r", newline="") as file:
        reader = csv.reader(file)
        next(reader, None)

        for row in reader:
            if len(row) != 64:
                continue

            try:
                label = row[0]
                features = [float(value) for value in row[1:]]

                X.append(features)
                y.append(label)

            except ValueError:
                continue

    if len(X) == 0:
        print("No training data available.")
        return

    X = np.array(X, dtype=np.float32)
    y = np.array(y)

    classes, counts = np.unique(y, return_counts=True)

    print("\nSamples collected:")

    for label, count in zip(classes, counts):
        print(label, ":", count)

    if len(classes) < 2:
        print("Collect samples for at least two different labels.")
        return

    if np.min(counts) < 2:
        print("Collect at least two samples for every label.")
        return

    # Create model
    model = RandomForestClassifier(
        n_estimators=150,
        random_state=42,
        class_weight="balanced"
    )

    # Train model
    model.fit(X, y)

    joblib.dump(model, MODEL_FILE)

    print("\nModel trained successfully!")
    print("Model saved as:", MODEL_FILE)

    # Training accuracy (not independent test accuracy)
    predictions = model.predict(X)
    accuracy = accuracy_score(y, predictions)

    print("Training accuracy:", round(accuracy * 100, 2), "%")


# ==========================================
# LIVE SIGN RECOGNITION
# ==========================================

def live_recognition():

    print("\n========== LIVE RECOGNITION ==========")

    if not os.path.exists(MODEL_FILE):
        print("Model not found. Train the model first.")
        return

    model = joblib.load(MODEL_FILE)

    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        print("ERROR: Webcam could not be opened.")
        return

    recognized_text = ""

    last_label = ""
    stable_start = None
    last_spoken = 0

    confidence_threshold = 0.70
    stability_duration = 1.0

    voice_enabled = False

    while True:

        success, frame = camera.read()

        if not success:
            break

        frame = cv2.flip(frame, 1)

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        results = hands.process(rgb_frame)

        prediction_text = "Show your hand"
        confidence_text = ""

        if results.multi_hand_landmarks:

            hand_landmarks = results.multi_hand_landmarks[0]

            mp_drawing.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

            features = extract_features(hand_landmarks)

            probabilities = model.predict_proba(
                [features]
            )[0]

            best_index = np.argmax(probabilities)

            predicted_label = model.classes_[best_index]

            confidence = probabilities[best_index]

            confidence_text = f"Confidence: {confidence * 100:.1f}%"

            if confidence >= confidence_threshold:

                prediction_text = predicted_label

                current_time = time.time()

                if predicted_label != last_label:
                    last_label = predicted_label
                    stable_start = current_time

                elif stable_start is not None:
                    if current_time - stable_start >= stability_duration:

                        # Prevent repeated additions
                        if not recognized_text.endswith(
                            predicted_label + " "
                        ):
                            recognized_text += predicted_label + " "

                            if (
                                voice_enabled
                                and engine is not None
                                and current_time - last_spoken > 1.0
                            ):
                                engine.say(predicted_label)
                                engine.runAndWait()
                                last_spoken = current_time

                        stable_start = None

            else:
                prediction_text = "Uncertain sign"
                last_label = ""
                stable_start = None

        else:
            last_label = ""
            stable_start = None

        # Display predicted sign
        cv2.putText(
            frame,
            "Prediction: " + prediction_text,
            (10, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            confidence_text,
            (10, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2
        )

        # Display recognized sentence
        cv2.putText(
            frame,
            "Text: " + recognized_text[-45:],
            (10, 110),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )

        cv2.putText(
            frame,
            "V: Voice ON/OFF | C: Clear | SPACE: Add space | Q: Quit",
            (10, frame.shape[0] - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 0),
            1
        )

        cv2.imshow("SignSpeak AI - Live Recognition", frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        elif key == ord("c"):
            recognized_text = ""
            print("Text cleared.")

        elif key == ord("v"):
            voice_enabled = not voice_enabled
            print("Voice output:", "ON" if voice_enabled else "OFF")

        elif key == 32:
            recognized_text += " "

    camera.release()
    cv2.destroyAllWindows()


# ==========================================
# MAIN MENU
# ==========================================

def main():

    while True:

        print("\n")
        print("======================================")
        print("       SIGN SPEAK AI SYSTEM")
        print(" Webcam-Based Sign Language Recognition")
        print("======================================")

        print("1. Collect Sign Language Data")
        print("2. Train Recognition Model")
        print("3. Start Live Recognition")
        print("4. Exit")

        choice = input("\nEnter your choice: ").strip()

        if choice == "1":
            collect_data()

        elif choice == "2":
            train_model()

        elif choice == "3":
            live_recognition()

        elif choice == "4":
            print("Thank you for using SignSpeak AI!")
            break

        else:
            print("Invalid choice. Try again.")


if __name__ == "__main__":
    main()
