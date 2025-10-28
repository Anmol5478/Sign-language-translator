import cv2
import mediapipe as mp
import numpy as np
import os

# Initialize Mediapipe
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.5)
mp_drawing = mp.solutions.drawing_utils

# Define gestures and create directories for saving data
gestures = ['hello', 'namaste']
for gesture in gestures:
    os.makedirs(f'data/{gesture}', exist_ok=True)

# Start webcam
cap = cv2.VideoCapture(0)
current_gesture = 'namaste'  # Change this to 'hello' or 'namaste' as needed
count = 0

print(f"Collecting data for gesture: {current_gesture}")
print("Press 'q' to quit.")

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        print("Ignoring empty frame.")
        continue

    # Flip image for mirror effect
    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # Extract landmarks
            landmarks = []
            for lm in hand_landmarks.landmark:
                landmarks.extend([lm.x, lm.y, lm.z])

            # Save landmarks to file
            np.savetxt(f'data/{current_gesture}/frame_{count}.txt', landmarks)
            count += 1
            print(f"Saved frame {count} for gesture '{current_gesture}'.")

    cv2.imshow('Collecting Data', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print(f"Data collection for gesture '{current_gesture}' completed.")