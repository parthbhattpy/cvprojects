import cv2
import mediapipe as mp
import pyautogui
import time

pyautogui.FAILSAFE = False

# ---------- MediaPipe ----------
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=1,  # ONLY ONE HAND (more stable)
    min_detection_confidence=0.8,
    min_tracking_confidence=0.8
)

cap = cv2.VideoCapture(0)

last_attack = 0
ATTACK_DELAY = 0.3

print("Karate Control Started")
print("1 finger = Punch (L)")
print("2 fingers = Kick (K)")
print("Move hand left/right to walk")
print("Press Q to quit")

# ---------- Finger Counter ----------
def count_fingers(hand):
    tips = [8, 12, 16, 20]
    fingers = 0

    for tip in tips:
        if hand.landmark[tip].y < hand.landmark[tip - 2].y:
            fingers += 1

    # thumb
    if abs(hand.landmark[4].x - hand.landmark[3].x) > 0.04:
        fingers += 1

    return fingers


while True:
    ok, frame = cap.read()
    if not ok:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    res = hands.process(rgb)

    # release movement by default
    pyautogui.keyUp('a')
    pyautogui.keyUp('d')

    if res.multi_hand_landmarks:

        hand = res.multi_hand_landmarks[0]

        # use wrist (stable)
        hx = int(hand.landmark[0].x * w)

        fingers = count_fingers(hand)

        # -------- MOVEMENT (POSITION BASED) --------
        if hx < w * 0.4:
            pyautogui.keyDown('a')

        elif hx > w * 0.6:
            pyautogui.keyDown('d')

        # -------- ATTACK (FINGERS) --------
        now = time.time()

        if now - last_attack > ATTACK_DELAY:

            if fingers == 1:
                pyautogui.press('l')
                last_attack = now

            elif fingers == 2:
                pyautogui.press('k')
                last_attack = now

    cv2.imshow("Karate Fighter Control", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


cap.release()
cv2.destroyAllWindows()
