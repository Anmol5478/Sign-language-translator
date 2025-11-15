import cv2
import mediapipe as mp
import numpy as np
import joblib
from collections import deque, Counter

# --------- Load model ----------
artifact = joblib.load('gesture_model.pkl')
gesture_model = artifact['model']
GESTURES = artifact['gestures']   # e.g. ['hello', 'namaste']

# Map gestures to readable text
GESTURE_TO_TEXT = {
    'hello': 'Hello',
    'namaste': 'Namaste',
    'heart': 'I love you ❤️',
    'thankyou': 'Thank you 🤝',
    'yes': 'Yes 👍',
    'no': 'No 👎'
}

# --------- Prediction smoothing ----------
PRED_WINDOW = 15
STABLE_RATIO = 0.6  
pred_history = deque(maxlen=PRED_WINDOW)

# --------- Sentence builder ----------
sentence = []

def add_word_from_gesture(gesture_name):
    text = GESTURE_TO_TEXT.get(gesture_name, gesture_name)
    if len(sentence) == 0 or sentence[-1] != text:
        sentence.append(text)

def get_sentence():
    return " ".join(sentence)

def clear_sentence():
    sentence.clear()

# --------- Mediapipe setup ----------
mp_drawing = mp.solutions.drawing_utils
mp_holistic = mp.solutions.holistic

def extract_hand_vector(hand_landmarks):
    coords = []
    for lm in hand_landmarks.landmark:
        coords.append([lm.x, lm.y, lm.z])
    coords = np.array(coords)
    base = coords[0].copy()
    coords -= base
    return coords.flatten().reshape(1, -1)

def get_stable_prediction(new_pred):
    if new_pred is not None:
        pred_history.append(new_pred)
    else:
        pred_history.append(None)

    valid_preds = [p for p in pred_history if p is not None]
    if not valid_preds:
        return None

    counts = Counter(valid_preds)
    label, count = counts.most_common(1)[0]

    if count / len(valid_preds) >= STABLE_RATIO:
        return GESTURES[label]
    return None


cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("❌ Cannot access camera.")
    exit()

with mp_holistic.Holistic(
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
) as holistic:

    try:
        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                continue

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = holistic.process(rgb)

            # Draw face (optional)
            if results.face_landmarks:
                mp_drawing.draw_landmarks(
                    frame,
                    results.face_landmarks,
                    mp_holistic.FACEMESH_TESSELATION,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=mp_drawing.DrawingSpec(
                        color=(255, 255, 255),
                        thickness=1,
                        circle_radius=1
                    )
                )

            # Pick right or left hand
            hand_landmarks = None
            if results.right_hand_landmarks:
                hand_landmarks = results.right_hand_landmarks
                mp_drawing.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_holistic.HAND_CONNECTIONS
                )
            elif results.left_hand_landmarks:
                hand_landmarks = results.left_hand_landmarks
                mp_drawing.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_holistic.HAND_CONNECTIONS
                )

            raw_label = None
            stable_gesture = None

            if hand_landmarks is not None:
                features = extract_hand_vector(hand_landmarks)
                pred = gesture_model.predict(features)[0]
                raw_label = GESTURES[pred]
                stable_gesture = get_stable_prediction(pred)
            else:
                stable_gesture = get_stable_prediction(None)

            if stable_gesture is not None:
                add_word_from_gesture(stable_gesture)

            # ----------- Center Bottom Sentence Display -----------
            sentence_text = get_sentence()

            color = (255, 200, 100)
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.9
            thickness = 2

            (text_width, text_height), _ = cv2.getTextSize(sentence_text, font, font_scale, thickness)

            x = int((frame.shape[1] - text_width) / 2)
            y = frame.shape[0] - 30

            cv2.putText(frame, sentence_text, (x, y), font, font_scale, color, thickness)
            # -------------------------------------------------------

            cv2.putText(frame, f"Raw: {raw_label if raw_label else '-'}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

            cv2.putText(frame, f"Stable: {stable_gesture if stable_gesture else '-'}",
                        (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            cv2.imshow('Sign Language Translator (Offline)', frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('c'):
                clear_sentence()

    except Exception as e:
        print(f"An error occurred: {e}")

    finally:
        cap.release()
        cv2.destroyAllWindows()
