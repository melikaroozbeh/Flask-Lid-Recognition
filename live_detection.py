
import time
import cv2
import torch
import numpy as np
import threading
import openvino as ov

from PIL import Image
from pathlib import Path

from transformers import (
    AutoProcessor,
    AutoModelForZeroShotObjectDetection,
    AutoImageProcessor
)


# --------------------------------
# 1. Paths and settings
# --------------------------------

project_dir = Path(__file__).resolve().parent

features_path = project_dir / "models" / "flask_lid_cropped_features.npz"
dinov2_path = project_dir / "models" / "dinov2-base"
ov_model_path = project_dir / "models" / "dinov2.xml"

SIMILARITY_THRESHOLD = 0.72

torch.set_num_threads(8)
torch.set_num_interop_threads(2)

device = "cuda" if torch.cuda.is_available() else "cpu"

print("CPU threads:", torch.get_num_threads())
print("Torch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("Grounding DINO device:", device)


# --------------------------------
# 2. Load reference embeddings
# --------------------------------

print("\nLoading reference embeddings...")

data = np.load(features_path)

reference_embeddings = data["embeddings"]
reference_names = data["names"]

print("Reference embeddings:", reference_embeddings.shape)


# --------------------------------
# 3. Load Grounding DINO
# --------------------------------

print("\nLoading Grounding DINO...")

grounding_id = "IDEA-Research/grounding-dino-tiny"

grounding_processor = AutoProcessor.from_pretrained(grounding_id)

grounding_model = AutoModelForZeroShotObjectDetection.from_pretrained(
    grounding_id
).to(device)

grounding_model.eval()


# --------------------------------
# 4. Load DINOv2 with OpenVINO
# --------------------------------

print("\nLoading DINOv2 OpenVINO...")

dinov2_processor = AutoImageProcessor.from_pretrained(
    dinov2_path,
    local_files_only=True
)

core = ov.Core()

ov_model = core.read_model(str(ov_model_path))

compiled_model = core.compile_model(
    ov_model,
    "CPU"
)

input_layer = compiled_model.input(0)
output_layer = compiled_model.output(0)

print("OpenVINO device: CPU")
print("DINOv2 OpenVINO loaded successfully!")


# --------------------------------
# 5. Image preprocessing
# --------------------------------

def make_square(image, fill=(0, 0, 0)):

    width, height = image.size
    side = max(width, height)

    square = Image.new("RGB", (side, side), fill)

    x = (side - width) // 2
    y = (side - height) // 2

    square.paste(image, (x, y))

    return square


def extract_embedding(image):

    image = make_square(image)

    inputs = dinov2_processor(
        images=image,
        return_tensors="pt"
    )

    pixel_values = inputs["pixel_values"].numpy()

    outputs = compiled_model({
        input_layer: pixel_values
    })[output_layer]

    embedding = outputs[:, 1:, :].mean(axis=1)

    embedding = embedding / np.linalg.norm(
        embedding,
        axis=1,
        keepdims=True
    )

    return embedding.squeeze()


# --------------------------------
# 6. Shared variables
# --------------------------------

latest_frame = None
frame_id = 0

last_boxes = []
last_labels = []

frame_lock = threading.Lock()
result_lock = threading.Lock()

frame_ready = threading.Event()

running = True

prompt = [
    "a detached round thermos lid with a wide silver metal rim, "
    "black recessed circular center, and a small black hinged "
    "drinking cover on one side"
]


# --------------------------------
# 7. AI processing thread
# --------------------------------

def detection_worker():

    global last_boxes, last_labels

    processed_frame_id = -1

    while running:

        frame_ready.wait()

        if not running:
            break

        with frame_lock:

            if latest_frame is None:
                frame_ready.clear()
                continue

            frame = latest_frame.copy()
            current_frame_id = frame_id

            frame_ready.clear()

        if current_frame_id == processed_frame_id:
            continue

        processed_frame_id = current_frame_id

        total_start = time.perf_counter()

        image = Image.fromarray(
            cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        )

        # Grounding DINO timing
        grounding_start = time.perf_counter()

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

        grounding_time = time.perf_counter() - grounding_start

        # DINOv2 timing
        embedding_start = time.perf_counter()

        new_boxes = []
        new_labels = []

        for box in result["boxes"]:

            x1, y1, x2, y2 = box.tolist()

            x1 = max(0, int(x1))
            y1 = max(0, int(y1))
            x2 = min(image.width, int(x2))
            y2 = min(image.height, int(y2))

            if x2 <= x1 or y2 <= y1:
                continue

            cropped_image = image.crop((x1, y1, x2, y2))

            query_embedding = extract_embedding(cropped_image)

            similarities = reference_embeddings @ query_embedding

            similarity = float(np.max(similarities))

            if similarity >= SIMILARITY_THRESHOLD:
                color = (0, 255, 0)
                label = f"Flask Lid: {similarity:.3f}"
            else:
                color = (0, 0, 255)
                label = f"Not Target: {similarity:.3f}"

            new_boxes.append((x1, y1, x2, y2))
            new_labels.append((label, color))

        embedding_time = time.perf_counter() - embedding_start

        total_time = time.perf_counter() - total_start

        inference_fps = 1.0 / total_time if total_time > 0 else 0

        print(
            f"Grounding DINO: {grounding_time * 1000:.0f} ms | "
            f"DINOv2: {embedding_time * 1000:.0f} ms | "
            f"Total: {total_time * 1000:.0f} ms | "
            f"Inference FPS: {inference_fps:.2f}"
        )

        with result_lock:
            last_boxes = new_boxes
            last_labels = new_labels


# --------------------------------
# 8. Start webcam
# --------------------------------

print("\nStarting webcam...")

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Cannot open webcam!")

cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

print("\nLive detection started!")
print("Press Q or ESC to quit.")


# --------------------------------
# 9. Start AI thread
# --------------------------------

worker = threading.Thread(
    target=detection_worker,
    daemon=True
)

worker.start()


# --------------------------------
# 10. Camera display loop
# --------------------------------

try:

    while True:

        ret, frame = cap.read()

        if not ret:
            print("Cannot read webcam frame.")
            break

        frame = cv2.resize(frame, (640, 480))

        with frame_lock:
            latest_frame = frame.copy()
            frame_id += 1

        frame_ready.set()

        with result_lock:
            boxes = last_boxes.copy()
            labels = last_labels.copy()

        for box, (label, color) in zip(boxes, labels):

            x1, y1, x2, y2 = box

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                color,
                2
            )

            cv2.putText(
                frame,
                label,
                (x1, max(25, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2
            )

        cv2.imshow("Flask Lid Recognition", frame)

        key = cv2.waitKey(10) & 0xFF

        if key in (ord("q"), ord("Q"), 27):
            break


finally:

    running = False
    frame_ready.set()

    cap.release()
    cv2.destroyAllWindows()

    worker.join(timeout=5)

    print("\nWebcam stopped.")
