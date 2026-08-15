import cv2
import mediapipe as mp
import numpy as np
import urllib.request
import math
import time


# ============================================================
# 1. DOWNLOAD MEDIAPIPE HAND LANDMARKER MODEL
# ============================================================

MODEL_URL = (
    "https://storage.googleapis.com/"
    "mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)

print("Loading hand detection model...")

try:
    model_data = urllib.request.urlopen(MODEL_URL, timeout=30).read()
except Exception as e:
    print("ERROR: Could not download the MediaPipe hand model.")
    print("Check your internet connection and try again.")
    print(f"Details: {e}")
    raise SystemExit(1)

print("Model loaded.")


# ============================================================
# 2. CREATE MEDIAPIPE HAND LANDMARKER
# ============================================================

BaseOptions = mp.tasks.BaseOptions
VisionRunningMode = mp.tasks.vision.RunningMode
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_buffer=model_data),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=1,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5,
)

landmarker = HandLandmarker.create_from_options(options)


# ============================================================
# 3. GEOMETRY FUNCTIONS
# ============================================================

def distance(a, b):
    """Calculate 3D Euclidean distance between two landmarks."""
    return math.sqrt(
        (a.x - b.x) ** 2
        + (a.y - b.y) ** 2
        + (a.z - b.z) ** 2
    )


def angle(a, b, c):
    """Return angle ABC in degrees."""
    ba = np.array([
        a.x - b.x,
        a.y - b.y,
        a.z - b.z,
    ], dtype=np.float64)

    bc = np.array([
        c.x - b.x,
        c.y - b.y,
        c.z - b.z,
    ], dtype=np.float64)

    denominator = np.linalg.norm(ba) * np.linalg.norm(bc)

    if denominator == 0:
        return 0.0

    cosine = np.dot(ba, bc) / denominator
    cosine = np.clip(cosine, -1.0, 1.0)

    return math.degrees(math.acos(cosine))


# ============================================================
# 4. FINGER DETECTION
# ============================================================

def is_finger_extended(hand, mcp, pip, dip, tip):
    """Determine whether a non-thumb finger is extended."""
    wrist = hand[0]

    pip_angle = angle(hand[mcp], hand[pip], hand[dip])
    dip_angle = angle(hand[pip], hand[dip], hand[tip])

    tip_distance = distance(hand[tip], wrist)
    pip_distance = distance(hand[pip], wrist)

    straight = pip_angle > 155 and dip_angle > 150
    stretched = tip_distance > pip_distance * 1.08

    return straight and stretched


def count_fingers(hand):
    """Return (number, states) where states = [thumb,index,middle,ring,pinky]."""

    # Index
    index_up = is_finger_extended(hand, 5, 6, 7, 8)

    # Middle
    middle_up = is_finger_extended(hand, 9, 10, 11, 12)

    # Ring
    ring_up = is_finger_extended(hand, 13, 14, 15, 16)

    # Pinky
    pinky_up = is_finger_extended(hand, 17, 18, 19, 20)

    # Thumb
    thumb_angle = angle(hand[2], hand[3], hand[4])
    thumb_straight = thumb_angle > 145

    thumb_spread = (
        distance(hand[4], hand[5])
        > distance(hand[3], hand[5]) * 1.05
    )

    thumb_up = thumb_straight and thumb_spread

    states = [
        thumb_up,
        index_up,
        middle_up,
        ring_up,
        pinky_up,
    ]

    return sum(states), states


# ============================================================
# 5. GESTURE RECOGNITION
# ============================================================

def recognize_gesture(states):
    """Return a meaningful name for the detected finger combination."""
    thumb, index, middle, ring, pinky = states
    count = sum(states)

    # Closed fist
    if count == 0:
        return "FIST"

    # One-finger gestures
    if count == 1:
        if thumb:
            return "THUMBS UP"
        if index:
            return "ONE FINGER"
        return "ONE FINGER GESTURE"

    # Common two-finger gesture
    if count == 2 and index and middle:
        return "PEACE SIGN"

    # Common three-finger gesture
    if count == 3 and index and middle and ring:
        return "THREE FINGERS"

    # Four fingers excluding thumb
    if count == 4 and index and middle and ring and pinky:
        return "FOUR FINGERS"

    # All five fingers
    if count == 5:
        return "OPEN PALM"

    # Any other combination
    return f"{count} FINGER GESTURE"


# ============================================================
# 6. DRAW HAND LANDMARKS
# ============================================================

CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]


def draw_hand(frame, hand):
    """Draw the 21 hand landmarks and their connections."""
    height, width = frame.shape[:2]
    points = []

    for landmark in hand:
        x = int(landmark.x * width)
        y = int(landmark.y * height)
        points.append((x, y))

        cv2.circle(frame, (x, y), 5, (0, 255, 0), -1)

    for start, end in CONNECTIONS:
        cv2.line(
            frame,
            points[start],
            points[end],
            (0, 255, 0),
            2,
        )

    return points


# ============================================================
# 7. SCREENSHOT FUNCTION
# ============================================================

def save_screenshot(frame, gesture, number):
    """Save the current annotated frame."""
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    filename = f"gesture_{timestamp}.png"

    if cv2.imwrite(filename, frame):
        print(
            f"Screenshot saved: {filename} | "
            f"Gesture: {gesture} | Number: {number}"
        )
    else:
        print("ERROR: Could not save screenshot.")


# ============================================================
# 8. OPEN CAMERA
# ============================================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("ERROR: Cannot open webcam.")
    landmarker.close()
    raise SystemExit(1)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)


# ============================================================
# 9. STABILITY / FPS SETTINGS
# ============================================================

recent_numbers = []
MAX_HISTORY = 5
frame_timestamp = 0

fps = 0.0
previous_time = time.time()


# ============================================================
# 10. LIVE CAMERA LOOP
# ============================================================

try:
    while True:
        success, frame = cap.read()

        if not success:
            print("ERROR: Cannot read camera frame.")
            break

        # Mirror camera for natural interaction
        frame = cv2.flip(frame, 1)

        # BGR -> RGB
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Create MediaPipe image
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb,
        )

        # MediaPipe VIDEO mode requires increasing timestamps
        frame_timestamp += 33

        result = landmarker.detect_for_video(
            mp_image,
            frame_timestamp,
        )

        number = None
        gesture = "NO HAND"
        states = [False, False, False, False, False]
        handedness = "-"

        # ====================================================
        # HAND FOUND
        # ====================================================
        if result.hand_landmarks:
            hand = result.hand_landmarks[0]

            if result.handedness and result.handedness[0]:
                handedness = result.handedness[0][0].category_name

            # Draw landmarks
            draw_hand(frame, hand)

            # Count fingers
            number, states = count_fingers(hand)

            # Recognize gesture
            gesture = recognize_gesture(states)

            # Smooth the displayed number
            recent_numbers.append(number)
            if len(recent_numbers) > MAX_HISTORY:
                recent_numbers.pop(0)

            values, counts = np.unique(
                recent_numbers,
                return_counts=True,
            )
            number = int(values[np.argmax(counts)])

            # Bounding box
            height, width = frame.shape[:2]
            xs = [int(lm.x * width) for lm in hand]
            ys = [int(lm.y * height) for lm in hand]

            x_min = max(min(xs) - 20, 0)
            x_max = min(max(xs) + 20, width - 1)
            y_min = max(min(ys) - 20, 0)
            y_max = min(max(ys) + 20, height - 1)

            cv2.rectangle(
                frame,
                (x_min, y_min),
                (x_max, y_max),
                (255, 200, 0),
                2,
            )

            cv2.putText(
                frame,
                f"Hand: {handedness}",
                (x_min, max(y_min - 10, 30)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 200, 0),
                2,
                cv2.LINE_AA,
            )

        else:
            # No hand: reset history so an old number is not shown
            recent_numbers.clear()

        # ====================================================
        # NUMBER DISPLAY
        # ====================================================
        if number is not None:
            cv2.putText(
                frame,
                f"NUMBER: {number}",
                (30, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.8,
                (0, 255, 0),
                5,
                cv2.LINE_AA,
            )
        else:
            cv2.putText(
                frame,
                "SHOW YOUR HAND",
                (30, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.1,
                (0, 0, 255),
                3,
                cv2.LINE_AA,
            )

        # ====================================================
        # GESTURE DISPLAY
        # ====================================================
        cv2.putText(
            frame,
            f"GESTURE: {gesture}",
            (30, 115),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            (255, 255, 0),
            3,
            cv2.LINE_AA,
        )

        # ====================================================
        # FINGER STATES
        # ====================================================
        labels = ["Thumb", "Index", "Middle", "Ring", "Pinky"]

        for i, label in enumerate(labels):
            text = f"{label}: {'UP' if states[i] else 'DOWN'}"
            text_color = (0, 255, 0) if states[i] else (0, 0, 255)

            cv2.putText(
                frame,
                text,
                (25, 165 + i * 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                text_color,
                2,
                cv2.LINE_AA,
            )

        # ====================================================
        # FPS
        # ====================================================
        current_time = time.time()
        elapsed = current_time - previous_time

        if elapsed > 0:
            current_fps = 1.0 / elapsed
            fps = current_fps if fps == 0 else (0.9 * fps + 0.1 * current_fps)

        previous_time = current_time

        cv2.putText(
            frame,
            f"FPS: {fps:.1f}",
            (frame.shape[1] - 150, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        # ====================================================
        # INSTRUCTIONS
        # ====================================================
        cv2.putText(
            frame,
            "Real-Time Finger & Gesture Recognition",
            (25, frame.shape[0] - 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        cv2.putText(
            frame,
            "S: Save Screenshot    Q: Exit",
            (25, frame.shape[0] - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        # ====================================================
        # SHOW CAMERA
        # ====================================================
        cv2.imshow("Finger Number & Gesture Recognition", frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("s"):
            save_screenshot(frame, gesture, number)

        elif key == ord("q"):
            break

finally:
    # ========================================================
    # CLEANUP
    # ========================================================
    cap.release()
    cv2.destroyAllWindows()
    landmarker.close()
    print("Program closed.")