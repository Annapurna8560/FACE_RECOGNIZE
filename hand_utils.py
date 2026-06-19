import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import cv2
import mediapipe as mp

mp_hands = None
hands = None

if hasattr(mp, "solutions") and hasattr(mp.solutions, "hands"):
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        max_num_hands=1,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.5,
    )
else:
    print(
        "MediaPipe hand detection is unavailable in this MediaPipe build. "
        "Use Python 3.12 with mediapipe==0.10.21 for hand login/logout gestures."
    )


def is_thumbs_up(hand_landmarks):
    if mp_hands is None:
        return False

    landmarks = hand_landmarks.landmark

    thumb_is_up = (
        landmarks[mp_hands.HandLandmark.THUMB_TIP].y
        < landmarks[mp_hands.HandLandmark.THUMB_IP].y
        < landmarks[mp_hands.HandLandmark.THUMB_MCP].y
    )

    fingers_folded = all(
        landmarks[tip].y > landmarks[pip].y
        for tip, pip in (
            (mp_hands.HandLandmark.INDEX_FINGER_TIP, mp_hands.HandLandmark.INDEX_FINGER_PIP),
            (mp_hands.HandLandmark.MIDDLE_FINGER_TIP, mp_hands.HandLandmark.MIDDLE_FINGER_PIP),
            (mp_hands.HandLandmark.RING_FINGER_TIP, mp_hands.HandLandmark.RING_FINGER_PIP),
            (mp_hands.HandLandmark.PINKY_TIP, mp_hands.HandLandmark.PINKY_PIP),
        )
    )

    return thumb_is_up and fingers_folded


def detect_hand_status(frame):
    if hands is None:
        return False, False

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if not result.multi_hand_landmarks:
        return False, False

    return True, is_thumbs_up(result.multi_hand_landmarks[0])


def detect_hand(frame):
    hand_present, _ = detect_hand_status(frame)
    return hand_present
