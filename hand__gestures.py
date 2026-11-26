import cv2
import mediapipe as mp
import math
import os
import time
import subprocess
import webbrowser


# ==============================
# MEDIAPIPE SETUP
# ==============================

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path="hand_landmarker.task"
    ),
    running_mode=VisionRunningMode.IMAGE,
    num_hands=1
)


# ==============================
# DISTANCE
# ==============================

def distance(a, b):
    return math.sqrt(
        (a.x - b.x) ** 2 +
        (a.y - b.y) ** 2
    )


# ==============================
# FINGER COUNTER
# ==============================

def count_fingers(hand):

    fingers = 0

    if hand[8].y < hand[6].y:
        fingers += 1

    if hand[12].y < hand[10].y:
        fingers += 1

    if hand[16].y < hand[14].y:
        fingers += 1

    if hand[20].y < hand[18].y:
        fingers += 1

    thumb_tip = hand[4]
    thumb_ip = hand[3]
    index_mcp = hand[5]

    if distance(thumb_tip, index_mcp) > distance(thumb_ip, index_mcp) * 1.2:
        fingers += 1

    return fingers


# ==============================
# ACTIONS
# ==============================

def perform_action(fingers):

    if fingers == 0:

        print("Opening WhatsApp...")
        webbrowser.open("https://web.whatsapp.com")


    elif fingers == 1:

        print("Opening YouTube...")
        webbrowser.open("https://www.youtube.com")


    elif fingers == 2:

        print("Opening Spotify...")
        webbrowser.open("https://open.spotify.com")


    elif fingers == 3:

        print("Opening VS Code...")

        try:
            subprocess.Popen("code")

        except:
            print("VS Code command not found.")


    elif fingers == 4:

        print("Opening File Explorer...")
        subprocess.Popen("explorer.exe")


    elif fingers == 5:

        print("Opening Chrome...")

        chrome_path = r"C:\Program Files\Google\Chrome\Application\chrome.exe"

        if os.path.exists(chrome_path):
            subprocess.Popen(chrome_path)

        else:
            print("Chrome was not found.")


# ==============================
# START CAMERA
# ==============================

with HandLandmarker.create_from_options(options) as landmarker:

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():

        print("ERROR: Could not open webcam.")
        exit()

    print("")
    print("==============================")
    print(" HAND GESTURE CONTROL STARTED ")
    print("==============================")
    print("")
    print("0 fingers -> WhatsApp")
    print("1 finger  -> YouTube")
    print("2 fingers -> Spotify")
    print("3 fingers -> VS Code")
    print("4 fingers -> File Explorer")
    print("5 fingers -> Chrome")
    print("")
    print("Press Q to quit.")
    print("")

    last_fingers = -1
    last_action_time = 0

    while True:

        success, frame = cap.read()

        if not success:
            print("Could not read webcam.")
            break

        frame = cv2.flip(frame, 1)

        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        result = landmarker.detect(mp_image)

        fingers = 0

        if result.hand_landmarks:

            hand = result.hand_landmarks[0]

            fingers = count_fingers(hand)

            h, w, _ = frame.shape

            for landmark in hand:

                x = int(landmark.x * w)
                y = int(landmark.y * h)

                cv2.circle(
                    frame,
                    (x, y),
                    6,
                    (0, 255, 0),
                    -1
                )

        cv2.putText(
            frame,
            f"Fingers: {fingers}",
            (30, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.5,
            (0, 255, 0),
            3
        )

        current_time = time.time()

        if fingers != last_fingers:

            if current_time - last_action_time > 2:

                perform_action(fingers)

                last_action_time = current_time
                last_fingers = fingers

        cv2.imshow(
            "Hand Gesture Control",
            frame
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()