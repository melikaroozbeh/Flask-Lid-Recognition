
import torch
import numpy as np

from PIL import Image, ImageDraw
from pathlib import Path

from transformers import (
    AutoProcessor,
    AutoModelForZeroShotObjectDetection,
    AutoImageProcessor,
    AutoModel
)


# --------------------------------
# 1. Paths and device
# --------------------------------

project_dir = Path(__file__).resolve().parent

reference_dir = project_dir / "dataset" / "reference" / "flask_lid"
test_dir = project_dir / "dataset" / "test" / "coco"

features_path = project_dir / "models" / "flask_lid_cropped_features.npz"
dinov2_path = project_dir / "models" / "dinov2-base"

output_dir = project_dir / "combined_results"
output_dir.mkdir(exist_ok=True)

device = "cuda" if torch.cuda.is_available() else "cpu"

print("Device:", device)


# --------------------------------
# 2. Load reference embeddings
# --------------------------------

print("\nLoading reference embeddings...")

data = np.load(features_path)

reference_embeddings = data["embeddings"]
reference_names = data["names"]

print("Reference embeddings:", reference_embeddings.shape)


# --------------------------------
# 3. Select positive test images
# --------------------------------

image_names = [
    path.name
    for path in test_dir.glob("*")
    if path.suffix.lower() in [".jpg", ".jpeg", ".png"]
]

print(f"Total positive test images: {len(image_names)}")


# --------------------------------
# 4. Load Grounding DINO
# --------------------------------

print("\nLoading Grounding DINO...")

grounding_id = "IDEA-Research/grounding-dino-tiny"

grounding_processor = AutoProcessor.from_pretrained(grounding_id)

grounding_model = AutoModelForZeroShotObjectDetection.from_pretrained(
    grounding_id
).to(device)

grounding_model.eval()


# --------------------------------
# 5. Load DINOv2
# --------------------------------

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


# --------------------------------
# 6. Make image square
# --------------------------------

def make_square(image, fill=(0, 0, 0)):

    width, height = image.size
    side = max(width, height)

    square = Image.new("RGB", (side, side), fill)

    x = (side - width) // 2
    y = (side - height) // 2

    square.paste(image, (x, y))

    return square


# --------------------------------
# 7. Extract embedding
# --------------------------------

def extract_embedding(image):

    image = make_square(image)

    inputs = dinov2_processor(
        images=image,
        return_tensors="pt"
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    with torch.no_grad():
        outputs = dinov2_model(**inputs)

    embedding = outputs.last_hidden_state[:, 1:, :].mean(dim=1)

    embedding = torch.nn.functional.normalize(
        embedding,
        p=2,
        dim=1
    )

    return embedding.cpu().numpy().squeeze()


# --------------------------------
# 8. Detection and verification
# --------------------------------

print("\nStarting positive test...\n")

for image_name in image_names:

    image_path = test_dir / image_name

    # Exclude current image from reference embeddings

    valid_indices = np.where(
        reference_names != image_path.name
    )[0]

    if len(valid_indices) == 0:
        raise ValueError("No other reference images available!")

    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)

    # Grounding DINO

    prompt = [
        "a detached round thermos lid with a wide silver metal rim, "
        "black recessed circular center, and a small black hinged "
        "drinking cover on one side"
    ]

    inputs = grounding_processor(
        images=image,
        text=prompt,
        return_tensors="pt"
    ).to(device)

    with torch.no_grad():
        outputs = grounding_model(**inputs)

    results = grounding_processor.post_process_grounded_object_detection(
        outputs,
        inputs.input_ids,
        threshold=0.40,
        text_threshold=0.30,
        target_sizes=[(image.height, image.width)]
    )

    result = results[0]

    print("Image:", image_path.name)
    print("Grounding DINO detections:", len(result["boxes"]))

    # Process every detected box

    for index, (box, detection_score) in enumerate(
        zip(result["boxes"], result["scores"])
    ):

        x1, y1, x2, y2 = box.tolist()

        x1 = max(0, int(x1))
        y1 = max(0, int(y1))
        x2 = min(image.width, int(x2))
        y2 = min(image.height, int(y2))

        if x2 <= x1 or y2 <= y1:
            continue

        cropped_image = image.crop((x1, y1, x2, y2))

        # DINOv2 embedding

        query_embedding = extract_embedding(cropped_image)

        # Cosine similarity

        similarities = (
            reference_embeddings[valid_indices] @ query_embedding
        )

        best_local_index = np.argmax(similarities)
        best_index = valid_indices[best_local_index]

        similarity = float(similarities[best_local_index])

        print("\nDetection:", index + 1)
        print("Grounding confidence:", round(float(detection_score), 3))
        print("DINOv2 similarity:", round(similarity, 3))
        print("Best reference:", reference_names[best_index])

        # Draw detection box and similarity

        label = f"Similarity: {similarity:.3f}"

        draw.rectangle(
            [x1, y1, x2, y2],
            outline="red",
            width=4
        )

        draw.text(
            (x1, max(0, y1 - 20)),
            label,
            fill="yellow"
        )

    # Save result

    output_path = output_dir / image_path.name
    image.save(output_path)

    print("\nSaved:", output_path)
    print("-" * 50)

print("\nPositive testing completed!")
