import os
import cv2
import numpy as np
import mediapipe as mp

# -----------------------------------
# FUNCTION: LANDMARKS → IMAGE
# -----------------------------------
def landmarks_to_image(hand_landmarks, img_size=96):
    img = np.zeros((img_size, img_size, 3), dtype=np.uint8)

    points = []
    for lm in hand_landmarks.landmark:
        x = int(lm.x * img_size)
        y = int(lm.y * img_size)
        points.append((x, y))

    for connection in mp.solutions.hands.HAND_CONNECTIONS:
        start_idx, end_idx = connection
        cv2.line(img, points[start_idx], points[end_idx], (255, 255, 255), 2)

    for x, y in points:
        cv2.circle(img, (x, y), 3, (255, 255, 255), -1)

    return img

# -----------------------------------
# SETTINGS
# -----------------------------------
DATA_DIR = './data/train'
IMG_SIZE = 96
dataset_size = 300

labels = [
    'A','B','C','D','E','F','G','H','I','J',
    'K','L','M','N','O','P','Q','R','S','T',
    'U','V','W','X','Y','Z','nothing'
]

os.makedirs(DATA_DIR, exist_ok=True)

# -----------------------------------
# MEDIAPIPE SETUP
# -----------------------------------
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.6
)

# -----------------------------------
# WEBCAM
# -----------------------------------
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Cannot open webcam")

# -----------------------------------
# DATA COLLECTION
# -----------------------------------
for label in labels:

    class_dir = os.path.join(DATA_DIR, label)
    os.makedirs(class_dir, exist_ok=True)

    print(f"\nCollecting {label}")

    # Wait for user
    while True:
        ret, frame = cap.read()
        frame = cv2.flip(frame, 1)

        cv2.putText(frame,
                    f'Ready for {label}? Press Q',
                    (40, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2)

        cv2.imshow('Data Collection', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    counter = 0

    while counter < dataset_size:
        ret, frame = cap.read()
        frame = cv2.flip(frame, 1)

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(frame_rgb)

        if label == "nothing":
            # Save real background (no hand)
            resized = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))

            cv2.imwrite(
                os.path.join(class_dir, f'{counter}.jpg'),
                resized
            )

            counter += 1

            if counter >= dataset_size:
                break

        else:
            if results.multi_hand_landmarks:

                for hand_landmarks in results.multi_hand_landmarks:

                    img = landmarks_to_image(hand_landmarks, IMG_SIZE)
                    cv2.imshow("Skeleton", img)

                    cv2.imwrite(
                        os.path.join(class_dir, f'{counter}.jpg'),
                        img
                    )

                    counter += 1

                    if counter >= dataset_size:
                        break

        cv2.putText(frame,
                    f'{label}: {counter}/{dataset_size}',
                    (40, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (255, 0, 0),
                    2)

        cv2.imshow('Data Collection', frame)

        if cv2.waitKey(1) & 0xFF == 27:
            cap.release()
            cv2.destroyAllWindows()
            exit()

    print(f"Done {label}")

cap.release()
cv2.destroyAllWindows()
print("Dataset complete")