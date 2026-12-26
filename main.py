"""
Real-Time Hand Gesture Recognition System
-----------------------------------------
Uses OpenCV for webcam capture, MediaPipe HandLandmarker for 21-landmark
hand tracking, and NumPy for simple rule-based gesture classification.
"""

from pathlib import Path
import time
import urllib.request

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
import numpy as np


# Official MediaPipe HandLandmarker model file (~7.5 MB)
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)
MODEL_PATH = Path(__file__).resolve().parent / "hand_landmarker.task"

# Landmark indices for finger tips and their corresponding PIP (middle) joints
FINGER_TIPS = [8, 12, 16, 20]   # Index, Middle, Ring, Pinky tips
FINGER_PIPS = [6, 10, 14, 18]   # Index, Middle, Ring, Pinky PIP joints


def ensure_model_downloaded(model_path: Path = MODEL_PATH) -> Path:
    """Download the MediaPipe hand_landmarker.task model if not present."""
    if model_path.exists():
        return model_path

    print("Downloading MediaPipe hand_landmarker.task model (first run only)...")
    try:
        urllib.request.urlretrieve(MODEL_URL, model_path)
        print(f"Model saved to: {model_path}")
    except Exception as exc:
        raise RuntimeError(
            f"Failed to download hand_landmarker.task from {MODEL_URL}: {exc}"
        ) from exc
    return model_path


def distance_2d(p1, p2) -> float:
    """Calculate the 2D Euclidean distance between two MediaPipe landmarks."""
    return float(np.linalg.norm([p1.x - p2.x, p1.y - p2.y]))


def is_thumb_extended(landmarks) -> bool:
    """
    Determine whether the thumb is extended outward from the palm.

    Comparing distances to both the pinky MCP (17) and index MCP (5) works for
    left and right hands and avoids false positives when the thumb is relaxed
    alongside a closed fist or four-finger pose.
    """
    thumb_tip = landmarks[4]
    thumb_ip = landmarks[3]
    thumb_mcp = landmarks[2]
    index_mcp = landmarks[5]
    pinky_mcp = landmarks[17]

    away_from_pinky = distance_2d(thumb_tip, pinky_mcp) > distance_2d(thumb_mcp, pinky_mcp) * 1.15
    away_from_index = distance_2d(thumb_tip, index_mcp) > distance_2d(thumb_ip, index_mcp)
    return away_from_pinky and away_from_index


def is_thumbs_up(landmarks) -> bool:
    """
    Check if the hand is making a 'Thumbs up' gesture:
    - Thumb tip is clearly above the thumb IP and MCP joints (smaller y = higher).
    - Thumb tip is above the index finger base (MCP, landmark 5).
    - All four other fingers are curled inward toward the wrist.
    """
    wrist = landmarks[0]
    thumb_tip = landmarks[4]
    thumb_ip = landmarks[3]
    thumb_mcp = landmarks[2]
    index_mcp = landmarks[5]

    thumb_pointing_up = (
        thumb_tip.y < thumb_ip.y < thumb_mcp.y
        and thumb_tip.y < index_mcp.y
    )

    four_fingers_curled = all(
        distance_2d(landmarks[tip], wrist) < distance_2d(landmarks[pip], wrist)
        for tip, pip in zip(FINGER_TIPS, FINGER_PIPS)
    )

    return thumb_pointing_up and four_fingers_curled


def count_extended_fingers(landmarks) -> tuple[bool, int]:
    """
    Count how many fingers are extended.

    Returns:
        (thumb_up, four_fingers_count)
    """
    thumb_up = is_thumb_extended(landmarks)

    # For Index, Middle, Ring, and Pinky: a finger is extended when its tip
    # is higher on screen (smaller y) than its PIP joint.
    four_fingers_count = 0
    for tip_id, pip_id in zip(FINGER_TIPS, FINGER_PIPS):
        if landmarks[tip_id].y < landmarks[pip_id].y:
            four_fingers_count += 1

    return thumb_up, four_fingers_count


def recognize_gesture(landmarks) -> str:
    """
    Classify the hand pose into one of the supported basic gestures
    using simple geometric rules on the 21 MediaPipe landmarks.
    """
    # Check Thumbs up first so it isn't misclassified as Closed fist or One finger
    if is_thumbs_up(landmarks):
        return "Thumbs up"

    thumb_up, four_fingers = count_extended_fingers(landmarks)
    total_fingers = four_fingers + (1 if thumb_up else 0)

    if total_fingers == 0:
        return "Closed fist"
    if total_fingers == 1:
        return "One finger"
    if total_fingers == 2:
        return "Two fingers"
    if total_fingers == 3:
        return "Three fingers"
    if total_fingers == 4:
        return "Four fingers"
    if total_fingers == 5:
        return "Open palm (five fingers)"

    return "Unknown"


def draw_status_banner(frame: np.ndarray, text: str, detected: bool) -> None:
    """Draw a clean, high-contrast banner at the top of the webcam window."""
    height, width, _ = frame.shape
    banner_height = 70

    # Semi-transparent dark header bar for readability
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (width, banner_height), (25, 25, 25), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

    text_color = (0, 255, 128) if detected else (0, 165, 255)
    cv2.putText(
        frame,
        text,
        (20, 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        text_color,
        2,
        cv2.LINE_AA,
    )

    # Bottom exit hint
    cv2.putText(
        frame,
        "Press 'Q' to quit",
        (20, height - 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (230, 230, 230),
        2,
        cv2.LINE_AA,
    )


def main() -> None:
    """Initialize webcam, run MediaPipe hand tracking, and display gestures."""
    try:
        model_path = ensure_model_downloaded()
    except RuntimeError as err:
        print(f"Error: {err}")
        return

    # Open the default laptop webcam (index 0)
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open the webcam.")
        print("Please check that your camera is connected and not used by another app.")
        return

    # Configure MediaPipe HandLandmarker for single-hand real-time video tracking
    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.7,
        min_tracking_confidence=0.6,
    )

    window_name = "Hand Gesture Recognition (Press Q to Exit)"
    start_time = time.monotonic()
    last_timestamp_ms = -1

    try:
        with vision.HandLandmarker.create_from_options(options) as landmarker:
            while True:
                success, frame = cap.read()
                if not success or frame is None:
                    print("Warning: Failed to read a frame from the webcam.")
                    break

                # Flip horizontally for a natural mirror-like view
                frame = cv2.flip(frame, 1)

                # MediaPipe expects RGB images, while OpenCV uses BGR
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

                # Ensure strictly increasing timestamps for VIDEO mode
                timestamp_ms = max(
                    last_timestamp_ms + 1,
                    int((time.monotonic() - start_time) * 1000),
                )
                last_timestamp_ms = timestamp_ms

                results = landmarker.detect_for_video(mp_image, timestamp_ms)

                if results.hand_landmarks:
                    # Only one hand is tracked (num_hands=1)
                    hand_landmarks = results.hand_landmarks[0]

                    # Draw the 21 hand landmarks and their connections
                    vision.drawing_utils.draw_landmarks(
                        frame,
                        hand_landmarks,
                        vision.HandLandmarksConnections.HAND_CONNECTIONS,
                        vision.drawing_styles.get_default_hand_landmarks_style(),
                        vision.drawing_styles.get_default_hand_connections_style(),
                    )

                    gesture = recognize_gesture(hand_landmarks)
                    draw_status_banner(frame, f"Gesture: {gesture}", detected=True)
                else:
                    draw_status_banner(frame, "No hand detected", detected=False)

                cv2.imshow(window_name, frame)

                # Exit when the user presses 'q' or 'Q'
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q") or key == ord("Q"):
                    break
    finally:
        # Always release the webcam and close OpenCV windows cleanly
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
