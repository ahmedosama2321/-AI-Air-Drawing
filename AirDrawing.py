import cv2
import mediapipe as mp
import numpy as np
from collections import deque



# Settings


CAMERA_INDEX = 0
WINDOW_NAME = "AI Air Drawing"

BRUSH_THICKNESS = 8
ERASER_THICKNESS = 40

# Colors are BGR because OpenCV uses BGR
COLORS = {
    "blue": (255, 0, 0),
    "green": (0, 255, 0),
    "red": (0, 0, 255),
    "yellow": (0, 255, 255),
    "white": (255, 255, 255)
}



# MediaPipe Setup


mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)



# Camera


cap = cv2.VideoCapture(CAMERA_INDEX)

if not cap.isOpened():
    print("ERROR: Could not open camera.")
    exit()



# Drawing Canvas


canvas = None

points = deque(maxlen=1024)

current_color = COLORS["blue"]
current_thickness = BRUSH_THICKNESS



# Helper Functions


def fingers_up(hand_landmarks):
    """
    Check which fingers are up.

    Returns:
        [thumb, index, middle, ring, pinky]
    """

    fingers = []

    # Index finger
    if hand_landmarks.landmark[8].y < hand_landmarks.landmark[6].y:
        fingers.append(1)
    else:
        fingers.append(0)

    # Middle finger
    if hand_landmarks.landmark[12].y < hand_landmarks.landmark[10].y:
        fingers.append(1)
    else:
        fingers.append(0)

    # Ring finger
    if hand_landmarks.landmark[16].y < hand_landmarks.landmark[14].y:
        fingers.append(1)
    else:
        fingers.append(0)

    # Pinky
    if hand_landmarks.landmark[20].y < hand_landmarks.landmark[18].y:
        fingers.append(1)
    else:
        fingers.append(0)

    # We don't use thumb for gestures
    fingers.insert(0, 0)

    return fingers


def draw_toolbar(frame):
    """
    Draw toolbar at the top of the screen.
    """

    cv2.rectangle(
        frame,
        (0, 0),
        (frame.shape[1], 80),
        (40, 40, 40),
        -1
    )

    # Blue
    cv2.rectangle(frame, (20, 15), (60, 55), COLORS["blue"], -1)

    # Green
    cv2.rectangle(frame, (80, 15), (120, 55), COLORS["green"], -1)

    # Red
    cv2.rectangle(frame, (140, 15), (180, 55), COLORS["red"], -1)

    # Yellow
    cv2.rectangle(frame, (200, 15), (240, 55), COLORS["yellow"], -1)

    # Eraser
    cv2.rectangle(frame, (270, 15), (330, 55), (180, 180, 180), -1)

    cv2.putText(
        frame,
        "CLEAR",
        (350, 43),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        "Q: Quit",
        (460, 43),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )


def select_color(x, y):
    """
    Select drawing color based on finger position.
    """

    global current_color, current_thickness

    if 15 <= x <= 65 and 10 <= y <= 60:
        current_color = COLORS["blue"]
        current_thickness = BRUSH_THICKNESS

    elif 75 <= x <= 125 and 10 <= y <= 60:
        current_color = COLORS["green"]
        current_thickness = BRUSH_THICKNESS

    elif 135 <= x <= 185 and 10 <= y <= 60:
        current_color = COLORS["red"]
        current_thickness = BRUSH_THICKNESS

    elif 195 <= x <= 245 and 10 <= y <= 60:
        current_color = COLORS["yellow"]
        current_thickness = BRUSH_THICKNESS

    elif 265 <= x <= 335 and 10 <= y <= 60:
        current_color = (0, 0, 0)
        current_thickness = ERASER_THICKNESS

    elif 345 <= x <= 440 and 10 <= y <= 60:
        points.clear()



# Main Loop


while True:

    ret, frame = cap.read()

    if not ret:
        print("ERROR: Could not read camera.")
        break

    # Flip camera so it feels like a mirror
    frame = cv2.flip(frame, 1)

    # Create canvas
    if canvas is None:
        canvas = np.zeros_like(frame)

    # Convert BGR -> RGB
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Detect hands
    results = hands.process(rgb_frame)

    draw_toolbar(frame)

    if results.multi_hand_landmarks:

        hand_landmarks = results.multi_hand_landmarks[0]

        # Draw hand landmarks
        mp_draw.draw_landmarks(
            frame,
            hand_landmarks,
            mp_hands.HAND_CONNECTIONS
        )

        h, w, _ = frame.shape

        # Index finger tip
        index_x = int(hand_landmarks.landmark[8].x * w)
        index_y = int(hand_landmarks.landmark[8].y * h)

        # Middle finger tip
        middle_x = int(hand_landmarks.landmark[12].x * w)
        middle_y = int(hand_landmarks.landmark[12].y * h)

        fingers = fingers_up(hand_landmarks)

       
        # Gesture 1: Index finger only
       

        if fingers[1] == 1 and fingers[2] == 0:

            # Check toolbar
            if index_y < 80:
                select_color(index_x, index_y)
                points.clear()

            else:

                points.append((index_x, index_y))

                # Draw the current stroke
                if len(points) > 1:

                    for i in range(1, len(points)):

                        if points[i - 1] is None or points[i] is None:
                            continue

                        cv2.line(
                            canvas,
                            points[i - 1],
                            points[i],
                            current_color,
                            current_thickness
                        )

       
        # Gesture 2: Index + Middle
       

        elif fingers[1] == 1 and fingers[2] == 1:

            # Stop drawing
            points.clear()

            # Two fingers = pointer mode
            cv2.circle(
                frame,
                (index_x, index_y),
                10,
                (255, 255, 255),
                -1
            )

        else:
            points.clear()

    else:
        points.clear()

    
    # Combine canvas with camera
    

    gray_canvas = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)

    _, mask = cv2.threshold(
        gray_canvas,
        20,
        255,
        cv2.THRESH_BINARY
    )

    mask_inv = cv2.bitwise_not(mask)

    camera_background = cv2.bitwise_and(
        frame,
        frame,
        mask=mask_inv
    )

    drawing = cv2.bitwise_and(
        canvas,
        canvas,
        mask=mask
    )

    final_frame = cv2.add(
        camera_background,
        drawing
    )

    # Toolbar again because drawing can cover it
    draw_toolbar(final_frame)

    # Show current color
    cv2.circle(
        final_frame,
        (700, 35),
        15,
        current_color,
        -1
    )

    cv2.putText(
        final_frame,
        "Index = Draw | Index + Middle = Move",
        (20, final_frame.shape[0] - 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

    cv2.imshow(WINDOW_NAME, final_frame)

   
    # Keyboard Controls
   

    key = cv2.waitKey(1) & 0xFF

    # Q = quit
    if key == ord("q"):
        break

    # C = clear
    elif key == ord("c"):
        canvas = np.zeros_like(frame)
        points.clear()



# Cleanup


cap.release()
hands.close()
cv2.destroyAllWindows()