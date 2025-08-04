import cv2
import os

name = input("Enter student name: ")
folder = "known_faces"
os.makedirs(folder, exist_ok=True)

cap = cv2.VideoCapture(0)

print("Press 's' to save image, 'q' to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    cv2.imshow("Register Face", frame)
    key = cv2.waitKey(1)

    if key == ord('s'):
        filepath = os.path.join(folder, f"{name}.jpg")
        cv2.imwrite(filepath, frame)
        print(f"Saved face for {name}")
        break
    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
