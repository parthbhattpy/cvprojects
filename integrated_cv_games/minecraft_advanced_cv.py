import cv2
import mediapipe as mp
import pyautogui
import time
from collections import deque

pyautogui.FAILSAFE = False

# ------------------ MediaPipe Setup ------------------
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.75,
    min_tracking_confidence=0.75
)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)
screen_w, screen_h = pyautogui.size()

# Camera control
prev_x, prev_y = None, None
POV_SENS = 0.45
DEAD_ZONE = 8

LEFT_BUF = deque(maxlen=5)
RIGHT_BUF = deque(maxlen=5)

pressed_keys = set()
mouse_down = False
last_jump = 0

# ------------------ Helper Functions ------------------
def press(key):
    if key not in pressed_keys:
        pyautogui.keyDown(key)
        pressed_keys.add(key)

def release(key):
    if key in pressed_keys:
        pyautogui.keyUp(key)
        pressed_keys.remove(key)

def release_all():
    for k in list(pressed_keys):
        pyautogui.keyUp(k)
        pressed_keys.remove(k)
    pyautogui.mouseUp(button='left')
    pyautogui.mouseUp(button='right')

def smooth(buf):
    if not buf:
        return -1
    return max(set(buf), key=buf.count)

def count_fingers(hand):
    tips = [8, 12, 16, 20]
    count = 0
    for tip in tips:
        if hand.landmark[tip].y < hand.landmark[tip - 2].y:
            count += 1

    # Thumb (stable for both hands)
    if abs(hand.landmark[4].x - hand.landmark[3].x) > 0.04:
        count += 1

    return count

def pinch(hand):
    t, i = hand.landmark[4], hand.landmark[8]
    return abs(t.x - i.x) < 0.03 and abs(t.y - i.y) < 0.03

def jump():
    global last_jump
    now = time.time()
    if now - last_jump < 0.6:
        return

    release('ctrl')  # sprint blocks jump in Bedrock
    pyautogui.keyDown('space')
    time.sleep(0.08)
    pyautogui.keyUp('space')
    last_jump = now

# ------------------ Main Loop ------------------
print("🎮 Advanced Minecraft Hand Control Started")
print("Press Q to quit")

while True:
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    left_hand = right_hand = None

    if results.multi_hand_landmarks and results.multi_handedness:
        for i, h in enumerate(results.multi_handedness):
            if h.classification[0].label == "Left":
                left_hand = results.multi_hand_landmarks[i]
            else:
                right_hand = results.multi_hand_landmarks[i]

    lf = rf = -1

    # ---------------- LEFT HAND (MOVEMENT) ----------------
    for k in ['w','a','s','d','ctrl','shift']:
        release(k)

    if left_hand:
        mp_draw.draw_landmarks(frame, left_hand, mp_hands.HAND_CONNECTIONS)
        LEFT_BUF.append(count_fingers(left_hand))
        lf = smooth(LEFT_BUF)

        if lf == 1:
            press('w')

        elif lf == 2:
            press('w')
            press('ctrl')   # RUN

        elif lf == 3:
            press('a')

        elif lf == 4:
            press('d')

        elif lf == 0:
            press('shift')

    # ---------------- RIGHT HAND (POV + ACTION) ----------------
    if right_hand:
        mp_draw.draw_landmarks(frame, right_hand, mp_hands.HAND_CONNECTIONS)
        RIGHT_BUF.append(count_fingers(right_hand))
        rf = smooth(RIGHT_BUF)

        # ---------- POV / CAMERA ----------
        ix = int(right_hand.landmark[8].x * screen_w)
        iy = int(right_hand.landmark[8].y * screen_h)

        if prev_x is not None:
            dx = ix - prev_x
            dy = iy - prev_y

            if abs(dx) > DEAD_ZONE or abs(dy) > DEAD_ZONE:
                pyautogui.moveRel(dx * POV_SENS, dy * POV_SENS)

        prev_x, prev_y = ix, iy

        # ---------- DIG ----------
        if rf == 0 and not mouse_down:
            pyautogui.mouseDown(button='left')
        # ---------- JUMP ----------
        if rf == 5:
            jump()

    cv2.putText(frame, f"L:{lf}  R:{rf}", (10,40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    cv2.imshow("Advanced Minecraft Control", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
release_all()
print("🛑 Program stopped")