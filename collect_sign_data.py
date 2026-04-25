import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import time
import numpy as np
import pickle
import os

MODEL_PATH = "hand_landmarker.task"

DATA_FOLDER = "collected_data"
os.makedirs(DATA_FOLDER, exist_ok=True)

CURRENT_GESTURE = "Y"          

gesture_path = os.path.join(DATA_FOLDER, CURRENT_GESTURE)
os.makedirs(gesture_path, exist_ok=True)
existing_files = [f for f in os.listdir(gesture_path) if f.endswith(".pkl")]
next_index = len(existing_files)

print(f"Собираем жест: {CURRENT_GESTURE}")
print(f"Уже есть файлов: {next_index}")
print("Пробел — сохранить текущий кадр | ESC — выход | q — тоже выход")

BaseOptions = python.BaseOptions
HandLandmarker = vision.HandLandmarker
HandLandmarkerOptions = vision.HandLandmarkerOptions
VisionRunningMode = vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=1,                           
    min_hand_detection_confidence=0.6,
    min_hand_presence_confidence=0.6,
    min_tracking_confidence=0.6
)

landmarker = HandLandmarker.create_from_options(options)

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("Ошибка открытия камеры")
    exit()

prev_time = time.time()

while True:
    ret, frame = cap.read()
    if not ret:
        print("Не удалось получить кадр")
        break

    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

    timestamp_ms = int(time.time() * 1000)

    detection_result = landmarker.detect_for_video(mp_image, timestamp_ms)

    landmarks_flat = None

    if detection_result.hand_landmarks:
        hand_landmarks = detection_result.hand_landmarks[0]

        landmarks_flat = []
        for lm in hand_landmarks:
            landmarks_flat.extend([lm.x, lm.y, lm.z])  

        for lm in hand_landmarks:
            x = int(lm.x * frame.shape[1])
            y = int(lm.y * frame.shape[0])
            cv2.circle(frame, (x, y), 6, (0, 255, 0), -1)

    cv2.putText(frame, f"Жест: {CURRENT_GESTURE} | Сохранено: {next_index}", (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)
    cv2.putText(frame, "Пробел = сохранить | ESC / q = выход", (20, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 255), 1)

    curr_time = time.time()
    fps = 1 / (curr_time - prev_time) if curr_time > prev_time else 0
    prev_time = curr_time
    cv2.putText(frame, f"FPS: {fps:.1f}", (20, 130),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    cv2.imshow("Сбор данных жестов", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord(' '):  
        if landmarks_flat is not None:
            file_path = os.path.join(gesture_path, f"{next_index:04d}.pkl")
            with open(file_path, "wb") as f:
                pickle.dump(landmarks_flat, f)
            next_index += 1
            print(f"Сохранено: {file_path}")
        else:
            print("Нет руки на кадре — не сохраняем")

    elif key == 27 or key == ord('q'):  # ESC или q — выход
        break

cap.release()
cv2.destroyAllWindows()
landmarker.close()

print(f"Сбор завершён. Для жеста '{CURRENT_GESTURE}' сохранено {next_index} примеров.")
print("Папка:", gesture_path)