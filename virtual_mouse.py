import cv2
import mediapipe as mp
import pyautogui
import numpy as np

# Initialize Mediapipe Hands
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(min_detection_confidence=0.8, min_tracking_confidence=0.8)

# Initialize Webcam
cap = cv2.VideoCapture(0)

# Screen & Camera Dimensions
screen_width, screen_height = pyautogui.size()
cam_width, cam_height = 640, 480

# Smoothing Parameters
smoothening = 4
prev_x, prev_y = 0, 0
curr_x, curr_y = 0, 0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Flip the Frame & Convert to RGB
    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb_frame)

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # Extract Finger Landmarks
            index_finger = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]
            middle_finger = hand_landmarks.landmark[mp_hands.HandLandmark.MIDDLE_FINGER_TIP]
            thumb_finger = hand_landmarks.landmark[mp_hands.HandLandmark.THUMB_TIP]

            # Map Hand Position to Screen Coordinates
            screen_x = np.interp(index_finger.x, [0, 1], [0, screen_width])
            screen_y = np.interp(index_finger.y, [0, 1], [0, screen_height])

            # Smooth Cursor Movement
            curr_x = prev_x + (screen_x - prev_x) / smoothening
            curr_y = prev_y + (screen_y - prev_y) / smoothening

            # Move Mouse Cursor
            pyautogui.moveTo(curr_x, curr_y)
            prev_x, prev_y = curr_x, curr_y

            # Calculate Distances for Gestures
            index_thumb_dist = np.hypot(index_finger.x - thumb_finger.x, index_finger.y - thumb_finger.y)
            index_middle_dist = np.hypot(index_finger.x - middle_finger.x, index_finger.y - middle_finger.y)

            # Left Click: Index & Thumb Pinch
            if index_thumb_dist < 0.05:
                pyautogui.click()

            # Scrolling Gesture: Move Index & Middle Fingers Together
            if index_middle_dist < 0.05:
                if index_finger.y < middle_finger.y:  # Scroll Up
                    pyautogui.scroll(10)
                elif index_finger.y > middle_finger.y:  # Scroll Down
                    pyautogui.scroll(-10)

    # Show Webcam Feed
    cv2.imshow("AI Virtual Mouse", frame)

    # Quit on 'q' Press
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()
