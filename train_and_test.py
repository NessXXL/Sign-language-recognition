import os
import pickle
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler  

DATA_ROOT = "collected_data"
GESTURES = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y']  
X = []
y = []

for label, gesture in enumerate(GESTURES):
    folder = os.path.join(DATA_ROOT, gesture)
    if not os.path.exists(folder):
        print(f"Папка {folder} не найдена — пропускаем")
        continue
    
    files = [f for f in os.listdir(folder) if f.endswith('.pkl')]
    print(f"{gesture}: найдено {len(files)} примеров")
    
    for file in files:
        path = os.path.join(folder, file)
        with open(path, 'rb') as f:
            landmarks = pickle.load(f)
        X.append(landmarks)
        y.append(label)

X = np.array(X)
y = np.array(y)

print(f"\nВсего примеров: {len(X)}")
print(f"Признаков на пример: {X.shape[1]} (должно быть 63 = 21×3)")

if len(X) == 0:
    print("Нет данных! Проверь папки и файлы .pkl")
    exit()

scaler = StandardScaler()
X = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

print(f"Train: {X_train.shape[0]} примеров")
print(f"Test:  {X_test.shape[0]} примеров")


model = RandomForestClassifier(
    n_estimators=150,          
    max_depth=12,
    min_samples_split=5,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)


y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"\nТочность на тесте: {acc:.3%}")

print("\nПодробный отчёт:")
print(classification_report(y_test, y_pred, target_names=GESTURES))

save_data = {
    'model': model,
    'gestures': GESTURES,
    'scaler': scaler
}

with open("sign_model_v1.pkl", "wb") as f:
    pickle.dump(save_data, f)

print("\nМодель сохранена → sign_model_v1.pkl")
print("Готово! Теперь можно запускать распознавание в реальном времени.")