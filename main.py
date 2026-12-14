
import torch
import numpy as np
import cv2

from PIL import Image
from pathlib import Path
from transformers import AutoImageProcessor, AutoModel


# ==========================================
# 1. Project Configuration
# ==========================================

project_dir = Path(__file__).resolve().parent

device = "cuda" if torch.cuda.is_available() else "cpu"

print("Using device:", device)


# ==========================================
# 2. Load DINOv2 Model
# ==========================================

model_path = project_dir / "models" / "dinov2-base"

processor = AutoImageProcessor.from_pretrained(
    model_path,
    local_files_only=True
)

model = AutoModel.from_pretrained(
    model_path,
    local_files_only=True
).to(device)

model.eval()

print("DINOv2 model loaded successfully!")


# ==========================================
# 3. Feature Extraction Function
# ==========================================

def extract_embedding(image):

    inputs = processor(
        images=image,
        return_tensors="pt"
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    with torch.no_grad():
        outputs = model(**inputs)

    embedding = outputs.last_hidden_state[:, 0, :]

    embedding = torch.nn.functional.normalize(
        embedding,
        p=2,
        dim=1
    )

    return embedding.cpu().numpy().squeeze()


# ==========================================
# 4. Load or Create Reference Embeddings
# ==========================================

reference_dir = (
    project_dir / "dataset" / "reference" / "flask_lid"
)

augmented_dir = (
    project_dir / "dataset" / "augmented" / "flask_lid"
)

features_path = (
    project_dir / "models" / "flask_lid_features.npz"
)


if features_path.exists():

    print("Loading saved reference embeddings...")

    data = np.load(features_path)

    reference_embeddings = data["embeddings"]
    reference_names = data["names"]

    print("Reference embeddings loaded successfully!")

else:

    print("Extracting reference and augmented image features...")

    reference_embeddings = []
    reference_names = []

    image_paths = (
        list(reference_dir.iterdir())
        + list(augmented_dir.iterdir())
    )

    for image_path in image_paths:

        if image_path.suffix.lower() not in [".jpg", ".jpeg", ".png"]:
            continue

        print("Processing:", image_path.name)

        image = Image.open(image_path).convert("RGB")

        embedding = extract_embedding(image)

        reference_embeddings.append(embedding)
        reference_names.append(image_path.name)

    if len(reference_embeddings) == 0:
        raise ValueError("No reference images found!")

    reference_embeddings = np.array(reference_embeddings)
    reference_names = np.array(reference_names)

    np.savez_compressed(
        features_path,
        embeddings=reference_embeddings,
        names=reference_names
    )

    print("Reference embeddings saved successfully!")
# ==========================================
# 5. Start Camera
# ==========================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Could not open camera!")

print("Camera started. Press 'q' to quit.")



# ==========================================
# 6. Live Camera + ROI Similarity Matching
# ==========================================

frame_count = 0
PROCESS_EVERY_N_FRAMES = 5

last_similarity = None
last_match_name = None
roi = None

print("Press 's' to select the lid region.")
print("Press 'r' to reset ROI.")
print("Press 'q' to quit.")

try:
    while True:
        ret, frame = cap.read()

        if not ret:
            print("Failed to capture frame.")
            break

        display_frame = frame.copy()

        # ----------------------------------
        # Draw selected ROI
        # ----------------------------------
        if roi is not None:
            x, y, w, h = roi

            cv2.rectangle(
                display_frame,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),
                2
            )

        # ----------------------------------
        # Extract embedding and compare
        # ----------------------------------
        if roi is not None:
            frame_count += 1

            if (
                frame_count % PROCESS_EVERY_N_FRAMES == 0
                or last_similarity is None
            ):
                x, y, w, h = roi

                cropped_frame = frame[y:y+h, x:x+w]

                if cropped_frame.size > 0:
                    rgb_frame = cv2.cvtColor(
                        cropped_frame,
                        cv2.COLOR_BGR2RGB
                    )

                    image = Image.fromarray(rgb_frame)

                    query_embedding = extract_embedding(image)

                    similarities = reference_embeddings @ query_embedding

                    best_index = np.argmax(similarities)

                    last_similarity = float(similarities[best_index])
                    last_match_name = reference_names[best_index]

        # ----------------------------------
        # Display similarity result
        # ----------------------------------
        if last_similarity is not None:
            cv2.putText(
                display_frame,
                f"Similarity: {last_similarity:.3f}",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

            cv2.putText(
                display_frame,
                f"Best match: {last_match_name}",
                (20, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

        # ----------------------------------
        # Show camera frame
        # ----------------------------------
        cv2.imshow("Flask Lid Recognition", display_frame)

        key = cv2.waitKey(1) & 0xFF

        # Select ROI
        if key == ord("s"):
            selected_roi = cv2.selectROI(
                "Flask Lid Recognition",
                frame,
                fromCenter=False,
                showCrosshair=True
            )

            x, y, w, h = map(int, selected_roi)

            if w > 0 and h > 0:
                roi = (x, y, w, h)

                last_similarity = None
                last_match_name = None
                frame_count = 0

                print("ROI selected successfully.")

        # Reset ROI
        elif key == ord("r"):
            roi = None
            last_similarity = None
            last_match_name = None
            frame_count = 0

            print("ROI reset. Press 's' to select again.")

        # Quit
        elif key == ord("q"):
            print("Camera stopped.")
            break

finally:
    cap.release()
    cv2.destroyAllWindows()
# ==========================================
# 7. Release Resources
# ==========================================

cap.release()
cv2.destroyAllWindows()

print("Camera closed.")
