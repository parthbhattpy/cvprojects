import cv2
import mediapipe as mp
import pyautogui
import time
import numpy as np

# ---------- Mediapipe NEW API ----------
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

pyautogui.FAILSAFE = False

# ---------- Load pose model ----------
base_options = python.BaseOptions(
    model_asset_path="pose_landmarker.task"
)

options = vision.PoseLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    output_segmentation_masks=False
)

pose = vision.PoseLandmarker.create_from_options(options)

# ---------- Camera ----------
cap = cv2.VideoCapture(0)

pressed = None  # track held key


print("Pose Control Started")
print("Lean LEFT -> move left")
print("Lean RIGHT -> move right")
print("Press Q to quit")


frame_id = 0

while True:
    ok, frame = cap.read()
    if not ok:
        break

    frame = cv2.flip(frame, 1)

    h, w, _ = frame.shape

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )

    frame_id += 1

    result = pose.detect_for_video(mp_image, frame_id)

    # release key by default
    if pressed:
        pyautogui.keyUp(pressed)
        pressed = None

    if result.pose_landmarks:

        landmarks = result.pose_landmarks[0]

        # use shoulders for steering
        left_shoulder = landmarks[11]
        right_shoulder = landmarks[12]

        lx = int(left_shoulder.x * w)
        rx = int(right_shoulder.x * w)

        center_x = (lx + rx) // 2

        # draw points
        cv2.circle(frame, (lx, int(left_shoulder.y*h)), 8, (0,255,0), -1)
        cv2.circle(frame, (rx, int(right_shoulder.y*h)), 8, (0,255,0), -1)
        cv2.circle(frame, (center_x, int(h/2)), 8, (0,0,255), -1)

        # ---------- Steering logic ----------
        if center_x < w * 0.4:
            pyautogui.keyDown('left')
            pressed = 'left'
            action = "LEFT"

        elif center_x > w * 0.6:
            pyautogui.keyDown('right')
            pressed = 'right'
            action = "RIGHT"

        else:
            action = "IDLE"

        cv2.putText(frame, action, (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    cv2.imshow("Pose Control (Latest Mediapipe)", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


cap.release()
cv2.destroyAllWindows()