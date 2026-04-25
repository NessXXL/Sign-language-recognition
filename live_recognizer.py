import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import pickle
import numpy as np
import time

MODEL_FILE = "sign_model_v1.pkl"       
HAND_MODEL = "hand_landmarker.task"    

with open(MODEL_FILE, "rb") as f:
    data = pickle.load(f)
    model = data['model']
    gestures = data['gestures']
    scaler = data['scaler']

print(f"Модель загружена. Распознаём {len(gestures)} жестов: {gestures}")

BaseOptions = python.BaseOptions
HandLandmarker = vision.HandLandmarker
HandLandmarkerOptions = vision.HandLandmarkerOptions
VisionRunningMode = vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=HAND_MODEL),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=1,
    min_hand_detection_confidence=0.6,
    min_hand_presence_confidence=0.6,
    min_tracking_confidence=0.6
)

landmarker = HandLandmarker.create_from_options(options)

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)    

if not cap.isOpened():
    print("Не удалось открыть камеру")
    print("Попробуй изменить backend в строке cap = ...")
    print("Или проверь права в Настройках Windows → Конфиденциальность → Камера")
    exit()

print("Распознавание запущено")
print(" Авто-добавление буквы, если уверенность > 60%")
print(" Пробел     → принудительно добавить текущую букву")
print(" Backspace  → удалить последнюю букву")
print(" Enter      → добавить пробел")
print(" q          → выход")

accumulated_text = ""
prev_gesture = None
prev_time = time.time()

while True:
    ret, frame = cap.read()
    if not ret:
        print("Не удалось получить кадр")
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    ts = int(time.time() * 1000)
    result = landmarker.detect_for_video(mp_image, ts)

    gesture_name = "—"
    current_prob = 0.0

    if result.hand_landmarks:
        hand_landmarks = result.hand_landmarks[0]

        lm_flat = []
        for lm in hand_landmarks:
            lm_flat.extend([lm.x, lm.y, lm.z])

        lm_array = np.array([lm_flat])
        lm_scaled = scaler.transform(lm_array)
        pred = model.predict(lm_scaled)[0]
        probs = model.predict_proba(lm_scaled)[0]
        current_prob = probs[pred]

        gesture_name = gestures[pred]

        for lm in hand_landmarks:
            x = int(lm.x * frame.shape[1])
            y = int(lm.y * frame.shape[0])
            cv2.circle(frame, (x, y), 5, (0, 255, 100), -1)


    prob_str = f" {current_prob:3.0%}" if current_prob > 0.1 else ""
    cv2.putText(frame, f"Sign: {gesture_name}{prob_str}", (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 0), 2)

    cv2.putText(frame, f"Text: {accumulated_text}", (20, 100),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 200, 255), 2)

    if gesture_name != "—" and current_prob > 0.70:
        if gesture_name != prev_gesture:
            accumulated_text += gesture_name
            prev_gesture = gesture_name
            print(f"Авто-добавлено: {gesture_name} ({current_prob:.0%})")

    key = cv2.waitKey(1) & 0xFF

    if key == ord(' '):         
        if gesture_name != "—":
            accumulated_text += gesture_name
            print(f"[Пробел] Добавлено: {gesture_name}")
        else:
            print("[Пробел] Нет руки в кадре")

    elif key == 8:               
        if accumulated_text:
            accumulated_text = accumulated_text[:-1]
            print("Удалена последняя буква")

    elif key == 13:              
        accumulated_text += " "
        print("Добавлен пробел")

    elif key == ord('q'):
        break

    curr_time = time.time()
    fps = 1 / (curr_time - prev_time) if curr_time > prev_time else 0
    prev_time = curr_time
    cv2.putText(frame, f"FPS: {fps:.1f}", (20, 140),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    cv2.imshow("Распознавание жестов", frame)

cap.release()
cv2.destroyAllWindows()
landmarker.close()

print("\nПрограмма завершена.")
print("Итоговый текст:", accumulated_text)