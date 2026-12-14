
import time
import torch
import numpy as np
import openvino as ov

from transformers import AutoModel


project_dir = r"D:\melika\Flask_Lid_Recognition"

model_path = project_dir + r"\models\dinov2-base"
ov_path = project_dir + r"\models\dinov2.xml"

device = "CPU"

print("Loading PyTorch model...")

torch_model = AutoModel.from_pretrained(
    model_path,
    local_files_only=True
)

torch_model.eval()

print("Loading OpenVINO model...")

core = ov.Core()

ov_model = core.read_model(ov_path)

compiled_model = core.compile_model(
    ov_model,
    device
)

# Same input for both models
dummy_input = np.random.randn(
    1, 3, 224, 224
).astype(np.float32)

# PyTorch inference
torch_input = torch.from_numpy(dummy_input)

with torch.no_grad():
    torch_output = torch_model(
        pixel_values=torch_input
    ).last_hidden_state.numpy()

# OpenVINO inference
input_layer = compiled_model.input(0)
output_layer = compiled_model.output(0)

ov_output = compiled_model({
    input_layer: dummy_input
})[output_layer]

# Accuracy comparison
max_diff = np.max(
    np.abs(torch_output - ov_output)
)

mean_diff = np.mean(
    np.abs(torch_output - ov_output)
)

print("\nOutput comparison:")
print("PyTorch shape:", torch_output.shape)
print("OpenVINO shape:", ov_output.shape)
print("Maximum difference:", max_diff)
print("Mean difference:", mean_diff)

# Warm-up
for _ in range(3):
    with torch.no_grad():
        torch_model(pixel_values=torch_input)

    compiled_model({input_layer: dummy_input})

# Benchmark
iterations = 20

start = time.perf_counter()

for _ in range(iterations):
    with torch.no_grad():
        torch_model(pixel_values=torch_input)

torch_time = (
    time.perf_counter() - start
) / iterations

start = time.perf_counter()

for _ in range(iterations):
    compiled_model({input_layer: dummy_input})

ov_time = (
    time.perf_counter() - start
) / iterations

print("\nSpeed comparison:")
print(f"PyTorch: {torch_time * 1000:.2f} ms")
print(f"OpenVINO: {ov_time * 1000:.2f} ms")

print(
    f"Speedup: {torch_time / ov_time:.2f}x"
)
