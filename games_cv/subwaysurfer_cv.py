

import cv2
import mediapipe as mp
import pyautogui
import time

pyautogui.FAILSAFE = False

# ------------ MediaPipe Setup ------------
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

last_action = 0
ACTION_DELAY = 0.25  # small delay = accurate but responsive

def can_act():
    global last_action
    now = time.time()
    if now - last_action > ACTION_DELAY:
        last_action = now
        return True
    return False

print("🏃 Subway Surfers – 3x3 Grid Hand Control")
print("Move hand between zones")
print("Press Q to quit")

while True:
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    # -------- Draw 3x3 Grid --------
    x1, x2 = int(w/3), int(2*w/3)
    y1, y2 = int(h/3), int(2*h/3)

    cv2.line(frame, (x1, 0), (x1, h), (255, 255, 255), 2)
    cv2.line(frame, (x2, 0), (x2, h), (255, 255, 255), 2)
    cv2.line(frame, (0, y1), (w, y1), (255, 255, 255), 2)
    cv2.line(frame, (0, y2), (w, y2), (255, 255, 255), 2)

    action_text = "IDLE"

    if results.multi_hand_landmarks:
        hand = results.multi_hand_landmarks[0]
        mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

        # Use WRIST (most stable landmark)
        hx = int(hand.landmark[0].x * w)
        hy = int(hand.landmark[0].y * h)

        # -------- Determine GRID CELL --------
        col = 0 if hx < x1 else (1 if hx < x2 else 2)
        row = 0 if hy < y1 else (1 if hy < y2 else 2)

        # -------- ACTION LOGIC --------
        if row == 0 and can_act():           # TOP ROW
            pyautogui.press('up')
            action_text = "JUMP"

        elif row == 2 and can_act():         # BOTTOM ROW
            pyautogui.press('down')
            action_text = "ROLL"

        elif row == 1 and col == 0 and can_act():  # MIDDLE LEFT
            pyautogui.press('left')
            action_text = "LEFT"

        elif row == 1 and col == 2 and can_act():  # MIDDLE RIGHT
            pyautogui.press('right')
            action_text = "RIGHT"

        else:
            action_text = "IDLE"

        cv2.circle(frame, (hx, hy), 10, (0, 255, 0), -1)

    cv2.putText(
        frame,
        f"Action: {action_text}",
        (10, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.imshow("Subway Surfers – 3x3 Grid Control", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("🛑 Program stopped")
