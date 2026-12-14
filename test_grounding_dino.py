
import torch
from PIL import Image, ImageDraw
from pathlib import Path
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection

project_dir = Path(__file__).resolve().parent
reference_dir = project_dir / "dataset" / "reference" / "flask_lid"
output_dir = project_dir / "grounding_results_new"
output_dir.mkdir(exist_ok=True)

image_names = ["5830327120192803217 (1).jpg"]

model_id = "IDEA-Research/grounding-dino-tiny"
device = "cuda" if torch.cuda.is_available() else "cpu"

print("Loading Grounding DINO...")

processor = AutoProcessor.from_pretrained(model_id)
model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id)
model = model.to(device)
model.eval()

print("Model loaded!\n")

for image_name in image_names:

    image_path = reference_dir / image_name

    if not image_path.exists():
        print("Image not found:", image_name)
        continue

    image = Image.open(image_path).convert("RGB")
    original_image = image.copy()

    inputs = processor(
        images=image,
        text = ["a detached round thermos lid with a wide silver metal rim, black recessed circular center, and a small black hinged drinking cover on one side"],
        return_tensors="pt"
    ).to(device)

    with torch.no_grad():
        outputs = model(**inputs)

    results = processor.post_process_grounded_object_detection(
        outputs,
        inputs.input_ids,
        threshold=0.40,
        text_threshold=0.30,
        target_sizes=[(image.height, image.width)]
    )

    result = results[0]
    draw = ImageDraw.Draw(image)

    print("Image:", image_name)
    print("Detections:", len(result["boxes"]))

    for box, score in zip(result["boxes"], result["scores"]):
        x1, y1, x2, y2 = box.tolist()

        draw.rectangle(
            [x1, y1, x2, y2],
            outline="red",
            width=4
        )

        print("Confidence:", round(score.item(), 3))
        print("Box:", [round(v, 1) for v in [x1, y1, x2, y2]])

    output_path = output_dir / image_name
    image.save(output_path)

    print("Saved:", output_path)
    print("-" * 50)

print("\nAll tests completed!")
