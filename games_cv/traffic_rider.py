import cv2
import mediapipe as mp
import pyautogui
import time

pyautogui.FAILSAFE = False

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

cap = cv2.VideoCapture(0)

last_action = 0

def count_fingers(hand):
    tips = [8, 12, 16, 20]
    fingers = 0

    for tip in tips:
        if hand.landmark[tip].y < hand.landmark[tip - 2].y:
            fingers += 1

    if abs(hand.landmark[4].x - hand.landmark[3].x) > 0.04:
        fingers += 1

    return fingers

print("1 finger = LEFT | 2 fingers = RIGHT")

while True:
    ok, frame = cap.read()
    if not ok:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    if results.multi_hand_landmarks:
        hand = results.multi_hand_landmarks[0]

        fingers = count_fingers(hand)
        now = time.time()

        if now - last_action > 0.25:
            if fingers == 1:
                pyautogui.press('left')
                last_action = now
            elif fingers == 2:
                pyautogui.press('right')
                last_action = now

    cv2.imshow("Traffic Rider", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
