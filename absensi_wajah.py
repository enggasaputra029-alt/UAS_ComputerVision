import cv2
import os
import time
import pickle
from datetime import datetime
from openpyxl import Workbook, load_workbook
import pyttsx3

# ===================== FILE & FOLDER =====================
ATTENDANCE_FILE = "absensi.xlsx"
IMAGE_FOLDER = "hasil"
os.makedirs(IMAGE_FOLDER, exist_ok=True)

# ===================== TEXT TO SPEECH (CEWE – INDONESIA) =====================
engine = pyttsx3.init("sapi5")
engine.setProperty("rate", 160)

voices = engine.getProperty("voices")
engine.setProperty("voice", voices[1].id)  # biasanya Microsoft Zira (cewe)

last_spoken = {}

def speak_attendance(name, status):
    now = time.time()
    if name in last_spoken and now - last_spoken[name] < 3:
        return  # delay suara 3 detik

    if status == "masuk":
        text = f"{name}, absensi masuk berhasil"
    else:
        text = f"{name}, absensi pulang berhasil"

    engine.say(text)
    engine.runAndWait()
    last_spoken[name] = now

# ===================== LOAD MODEL =====================
recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read("face_model.yml")

with open("labels.pkl", "rb") as f:
    label_ids = pickle.load(f)   # {0: "Putra", 1: "Budi"}

# ===================== FACE DETECTOR =====================
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# ===================== EXCEL =====================
if not os.path.exists(ATTENDANCE_FILE):
    wb = Workbook()
    ws = wb.active
    ws.append(["Nama", "Tanggal", "Jam Masuk", "Jam Pulang"])
    wb.save(ATTENDANCE_FILE)

attendance_cooldown = {}

def mark_attendance(name, frame):
    now_ts = time.time()
    if name in attendance_cooldown and now_ts - attendance_cooldown[name] < 5:
        return  # delay absensi 5 detik

    attendance_cooldown[name] = now_ts

    now = datetime.now()
    tanggal = now.strftime("%Y-%m-%d")
    jam = now.strftime("%H:%M:%S")

    wb = load_workbook(ATTENDANCE_FILE)
    ws = wb.active

    for row in ws.iter_rows(min_row=2):
        if row[0].value == name and row[1].value == tanggal:
            if row[3].value is None:
                row[3].value = jam
                wb.save(ATTENDANCE_FILE)
                speak_attendance(name, "pulang")
            return

    ws.append([name, tanggal, jam, ""])
    wb.save(ATTENDANCE_FILE)

    img_name = f"{IMAGE_FOLDER}/{name}_{tanggal}_{jam.replace(':','-')}.jpg"
    cv2.imwrite(img_name, frame)

    speak_attendance(name, "masuk")

# ===================== WEBCAM =====================
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,   # kamera lebih responsif
        minNeighbors=4,
        minSize=(80, 80)
    )

    for (x, y, w, h) in faces:
        face_roi = gray[y:y+h, x:x+w]
        face_roi = cv2.resize(face_roi, (200, 200))

        label, confidence = recognizer.predict(face_roi)

        if confidence < 60:
            name = label_ids[label]
            mark_attendance(name, frame)
        else:
            name = "Unknown"

        text = f"{name} ({confidence:.1f})"
        cv2.putText(frame, text, (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.rectangle(frame, (x, y), (x + w, y + h),
                      (255, 0, 0), 2)

    cv2.imshow("ABSENSI WAJAH", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
