import os
import numpy as np
import pickle
from PIL import Image

from facenet_pytorch import InceptionResnetV1
from sklearn.svm import SVC
from sklearn.preprocessing import LabelEncoder
import torch

# -------------------------
# Load FaceNet Model
# -------------------------
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

facenet = InceptionResnetV1(
    pretrained='vggface2'
).eval().to(device)

# -------------------------
# Dataset Path
# -------------------------
DATASET_PATH = "dataset"

embeddings = []
labels = []

# -------------------------
# Read Images
# -------------------------
for person_name in os.listdir(DATASET_PATH):

    person_folder = os.path.join(DATASET_PATH, person_name)

    if not os.path.isdir(person_folder):
        continue

    print(f"Processing {person_name}...")

    for image_name in os.listdir(person_folder):

        image_path = os.path.join(person_folder, image_name)

        try:
            img = Image.open(image_path).convert('RGB')
            img = img.resize((160, 160))

            img = np.array(img).astype(np.float32)
            img = img / 255.0

            img = torch.tensor(img)
            img = img.permute(2, 0, 1)
            img = img.unsqueeze(0).to(device)

            with torch.no_grad():
                embedding = facenet(img)

            embeddings.append(
                embedding.cpu().numpy()[0]
            )

            labels.append(person_name)

        except Exception as e:
            print("Error:", image_path)

# -------------------------
# Convert Data
# -------------------------
X = np.array(embeddings)

encoder = LabelEncoder()
y = encoder.fit_transform(labels)

print("Total Images:", len(X))
print("Total Persons:", len(encoder.classes_))

# -------------------------
# Train SVM
# -------------------------
svm_model = SVC(
    kernel='rbf',
    probability=True,
    C=10
)

svm_model.fit(X, y)

# -------------------------
# Save Model
# -------------------------
with open("svm_model.pkl", "wb") as f:
    pickle.dump(svm_model, f)

with open("label_encoder.pkl", "wb") as f:
    pickle.dump(encoder, f)

print("\nTraining Completed Successfully!")
print("Saved:")
print(" - svm_model.pkl")
print(" - label_encoder.pkl")