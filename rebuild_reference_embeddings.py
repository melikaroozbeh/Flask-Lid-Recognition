
from pathlib import Path

import torch
import numpy as np
from PIL import Image

from transformers import (
    AutoProcessor,
    AutoModelForZeroShotObjectDetection,
    AutoImageProcessor,
    AutoModel
)


# Paths
project_dir = Path(__file__).resolve().parent

reference_dir = project_dir / "dataset" / "reference" / "flask_lid"
dinov2_path = project_dir / "models" / "dinov2-base"

features_path = project_dir / "models" / "flask_lid_cropped_features.npz"


# Device
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", device)


# Load Grounding DINO
print("\nLoading Grounding DINO...")

grounding_model_id = "IDEA-Research/grounding-dino-tiny"

grounding_processor = AutoProcessor.from_pretrained(
    grounding_model_id
)

grounding_model = AutoModelForZeroShotObjectDetection.from_pretrained(
    grounding_model_id
).to(device)

grounding_model.eval()


# Load DINOv2
print("\nLoading DINOv2...")

dinov2_processor = AutoImageProcessor.from_pretrained(
    dinov2_path,
    local_files_only=True
)

dinov2_model = AutoModel.from_pretrained(
    dinov2_path,
    local_files_only=True
).to(device)

dinov2_model.eval()


# Make image square without changing aspect ratio
def make_square(image, fill=(0, 0, 0)):

    width, height = image.size
    side = max(width, height)

    square = Image.new("RGB", (side, side), fill)

    x = (side - width) // 2
    y = (side - height) // 2

    square.paste(image, (x, y))

    return square


# Extract DINOv2 embedding
def extract_embedding(image):

    image = make_square(image)

    inputs = dinov2_processor(
        images=image,
        return_tensors="pt"
    ).to(device)

    with torch.inference_mode():
        outputs = dinov2_model(**inputs)

    embedding = outputs.last_hidden_state[:, 1:, :].mean(dim=1)

    embedding = torch.nn.functional.normalize(
        embedding,
        p=2,
        dim=1
    )

    return embedding.cpu().numpy()[0]


# Find and crop lid
def detect_lid(image):

    inputs = grounding_processor(
        images=image,
        text=[["a round black and silver thermos flask lid"]],
        return_tensors="pt"
    ).to(device)

    with torch.inference_mode():
        outputs = grounding_model(**inputs)

    results = grounding_processor.post_process_grounded_object_detection(
        outputs,
        inputs.input_ids,
        threshold=0.40,
        text_threshold=0.30,
        target_sizes=[(image.height, image.width)]
    )[0]

    if len(results["boxes"]) == 0:
        return None, None

    best_index = torch.argmax(results["scores"]).item()

    box = results["boxes"][best_index].cpu().numpy()
    confidence = results["scores"][best_index].item()

    x1, y1, x2, y2 = box

    x1 = max(0, int(x1))
    y1 = max(0, int(y1))
    x2 = min(image.width, int(x2))
    y2 = min(image.height, int(y2))

    cropped_image = image.crop((x1, y1, x2, y2))

    return cropped_image, confidence


# Process reference images
print("\nStarting reference embedding extraction...")

image_paths = sorted([
    p for p in reference_dir.iterdir()
    if p.suffix.lower() in [".jpg", ".jpeg", ".png"]
])

embeddings = []
names = []
failed_images = []

for image_path in image_paths:

    print("\nProcessing:", image_path.name)

    image = Image.open(image_path).convert("RGB")

    cropped_image, confidence = detect_lid(image)

    if cropped_image is None:
        print("No lid detected!")
        failed_images.append(image_path.name)
        continue

    embedding = extract_embedding(cropped_image)

    embeddings.append(embedding)
    names.append(image_path.name)

    print("Grounding confidence:", round(confidence, 3))
    print("Crop size:", cropped_image.size)

# Save embeddings
if len(embeddings) == 0:
    raise ValueError("No reference embeddings were generated!")

embeddings = np.array(embeddings)
names = np.array(names)

np.savez_compressed(
    features_path,
    embeddings=embeddings,
    names=names
)

print("\nReference embeddings saved!")
print("Embeddings shape:", embeddings.shape)
print("Successful images:", len(names))
print("Failed images:", len(failed_images))

if failed_images:
    print("\nImages without detection:")
    for name in failed_images:
        print(name)

print("\nSaved to:", features_path)
