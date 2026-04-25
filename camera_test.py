import cv2

cap = cv2.VideoCapture(0, cv2.CAP_MSMF)   
# cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
# cap = cv2.VideoCapture(0, cv2.CAP_ANY)

if not cap.isOpened():
    print("Ошибка: камера не открыта")
    print("Проверь права в Настройках → Конфиденциальность → Камера")
    exit()

print("Камера открыта! Показываем 10 секунд...")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Не удалось прочитать кадр")
        break

    cv2.imshow("Тест камеры — q для выхода", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()