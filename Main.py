import cv2
import mediapipe as mp
import numpy as np
import joblib  # For loading the trained model

# Load the trained gesture recognition model
gesture_model = joblib.load('gesture_model.pkl')  # Ensure this file exists
gestures = [ 'Hello', 'Namaste']  # Labels for the gestures

# Initialize Mediapipe solutions
mp_drawing = mp.solutions.drawing_utils
mp_holistic = mp.solutions.holistic

# Access the webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("❌ Cannot access camera.")
    exit()

# Create Holistic object
with mp_holistic.Holistic(
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
) as holistic:

    try:
        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                print("Ignoring empty frame.")
                continue

            # Flip image for mirror effect
            frame = cv2.flip(frame, 1)

            # Convert BGR to RGB
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = holistic.process(rgb)

            # Draw face landmarks
            if results.face_landmarks:            
                mp_drawing.draw_landmarks(
                    frame,
                    results.face_landmarks,
                    mp_holistic.FACEMESH_TESSELATION,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=mp_drawing.DrawingSpec(color=(255, 255, 255), thickness=1, circle_radius=1)
                )

            # Draw right hand landmarks and predict gesture
            if results.right_hand_landmarks:
                mp_drawing.draw_landmarks(
                    frame,
                    results.right_hand_landmarks,
                    mp_holistic.HAND_CONNECTIONS,
                    mp_drawing.DrawingSpec(color=(255, 0, 0), thickness=2, circle_radius=3),  # Red points
                    mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2)  # Green connections
                )

                # Extract landmarks for prediction
                landmarks = []
                for lm in results.right_hand_landmarks.landmark:
                    landmarks.extend([lm.x, lm.y, lm.z])

                # Predict gesture
                landmarks = np.array(landmarks).reshape(1, -1)
                prediction = gesture_model.predict(landmarks)
                gesture = gestures[prediction[0]]

                # Display the predicted gesture
                cv2.putText(frame, f'Gesture: {gesture}', (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            # Draw left hand landmarks
            if results.left_hand_landmarks:
                mp_drawing.draw_landmarks(
                    frame,
                    results.left_hand_landmarks,
                    mp_holistic.HAND_CONNECTIONS,
                    mp_drawing.DrawingSpec(color=(0, 0, 255), thickness=2, circle_radius=3),  # Blue points
                    mp_drawing.DrawingSpec(color=(255, 255, 0), thickness=2)  # Yellow connections
                )

            # Show result
            cv2.imshow('Face & Hand Detection', frame)

            # Quit when pressing 'q'
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break

    except Exception as e:
        print(f"An error occurred: {e}")

    finally:
        # Release resources
        cap.release()
        cv2.destroyAllWindows()
