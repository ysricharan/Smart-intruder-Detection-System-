import cv2
import os

# Enter person's name
person_name = input("Enter Person Name: ")

# Number of images to collect
MAX_IMAGES = 200

# Create folder
dataset_path = os.path.join("dataset", person_name)
os.makedirs(dataset_path, exist_ok=True)

# Load face detector
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# Open webcam
cap = cv2.VideoCapture(0)

count = 0

print("Collecting images...")
print("Press Q to quit.")

while True:
    ret, frame = cap.read()

    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.3,
        minNeighbors=5,
        minSize=(50, 50)
    )

    for (x, y, w, h) in faces:

        # Crop face
        face = frame[y:y+h, x:x+w]

        # Resize face
        face = cv2.resize(face, (160, 160))

        # Save image
        image_path = os.path.join(
            dataset_path,
            f"{person_name}_{count+1}.jpg"
        )

        cv2.imwrite(image_path, face)

        count += 1

        # Draw rectangle
        cv2.rectangle(
            frame,
            (x, y),
            (x+w, y+h),
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"Images: {count}/{MAX_IMAGES}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        if count >= MAX_IMAGES:
            break

    cv2.imshow("Dataset Collection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

    if count >= MAX_IMAGES:
        break

cap.release()
cv2.destroyAllWindows()

print(f"\nDataset collection completed.")
print(f"Saved {count} images in: {dataset_path}")
