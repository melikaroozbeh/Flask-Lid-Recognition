
import torch
import torch.nn as nn

from transformers import AutoModel


model_path = r"D:\melika\Flask_Lid_Recognition\models\dinov2-base"

output_path = r"D:\melika\Flask_Lid_Recognition\models\dinov2.onnx"


print("Loading DINOv2...")

model = AutoModel.from_pretrained(
    model_path,
    local_files_only=True
)

model.eval()


class DINOv2ONNX(nn.Module):

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, pixel_values):

        outputs = self.model(
            pixel_values=pixel_values
        )

        return outputs.last_hidden_state


export_model = DINOv2ONNX(model)

dummy_input = torch.randn(1, 3, 224, 224)


print("Exporting to ONNX...")

torch.onnx.export(
    export_model,
    dummy_input,
    output_path,
    input_names=["pixel_values"],
    output_names=["last_hidden_state"],
    dynamic_axes={
        "pixel_values": {0: "batch"},
        "last_hidden_state": {0: "batch"}
    },
    opset_version=17,
    dynamo=False
)

print("\nONNX export completed!")
print("Saved to:", output_path)
