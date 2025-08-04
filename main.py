import cv2
from deepface import DeepFace
import os
import pandas as pd
from datetime import datetime

# Directory with known face images
known_dir = "known_faces"
attendance_file = "attendance.csv"

# Load all known face images
known_faces = {}
for img_name in os.listdir(known_dir):
    path = os.path.join(known_dir, img_name)
    name = os.path.splitext(img_name)[0]
    known_faces[name] = path

# Initialize webcam
cap = cv2.VideoCapture(0)
marked_today = set()

def mark_attendance(name):
    now = datetime.now()
    dt_string = now.strftime('%Y-%m-%d,%H:%M:%S')
    df = pd.DataFrame([[name, dt_string]], columns=["Name", "Timestamp"])
    df.to_csv(attendance_file, mode='a', header=not os.path.exists(attendance_file), index=False)
    print(f"✅ Attendance marked for {name} at {dt_string}")

print("🟢 Starting Smart Attendance System... Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    try:
        for student, path in known_faces.items():
            result = DeepFace.verify(frame, path, enforce_detection=False)
            if result["verified"] and student not in marked_today:
                mark_attendance(student)
                marked_today.add(student)
                cv2.putText(frame, f"{student} - Present", (30, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                break
    except Exception as e:
        print("Error:", e)

    cv2.imshow("Smart Attendance System", frame)

    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
