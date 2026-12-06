
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np

from pathlib import Path
from torchvision import datasets
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights


# ================================================
# 1. PROJECT CONFIGURATION
# ================================================

PROGRAM_DIR = Path(__file__).resolve().parent

DATA_DIR = PROGRAM_DIR / "data"

OUTPUT_DIR = PROGRAM_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)


# ================================================
# 2. LOAD PRETRAINED MOBILENETV2
# ================================================

weights = MobileNet_V2_Weights.DEFAULT

model = mobilenet_v2(weights=weights)

model.classifier[1] = nn.Linear(
    model.last_channel,
    10
)

# Load our partially fine-tuned model
model_path = OUTPUT_DIR / "mobilenet_partial.pth"

if not model_path.exists():
    raise FileNotFoundError(
        "mobilenet_partial.pth not found. "
        "Run 03_mobilenet_transfer.py first."
    )

checkpoint = torch.load(
    model_path,
    map_location=device,
    weights_only=True
)

model.load_state_dict(checkpoint)

model = model.to(device)
model.eval()

print("Fine-tuned MobileNetV2 loaded successfully!")


# ================================================
# 3. LOAD CIFAR-10 TEST IMAGE
# ================================================

test_dataset = datasets.CIFAR10(
    root=str(DATA_DIR),
    train=False,
    download=False,
    transform=weights.transforms()
)

classes = test_dataset.classes

# Select one test image
image_index = 0

image_tensor, true_label = test_dataset[image_index]

input_tensor = image_tensor.unsqueeze(0).to(device)

print("True class:", classes[true_label])


# ================================================
# 4. PREPARE IMAGE FOR DISPLAY
# ================================================

mean = torch.tensor(
    (0.485, 0.456, 0.406)
).view(3, 1, 1)

std = torch.tensor(
    (0.229, 0.224, 0.225)
).view(3, 1, 1)

original_image = (
    image_tensor.cpu() * std + mean
).clamp(0, 1)

original_image = original_image.permute(
    1, 2, 0
).numpy()


# ================================================
# 5. FEATURE MAP VISUALIZATION
# ================================================

feature_storage = {}


def feature_hook(module, inputs, output):

    feature_storage["maps"] = output.detach().cpu()


# Capture intermediate activations
feature_layer = model.features[3]

handle = feature_layer.register_forward_hook(
    feature_hook
)

with torch.no_grad():

    predictions = model(input_tensor)

handle.remove()

predicted_class = predictions.argmax(dim=1).item()

print("Predicted class:", classes[predicted_class])

feature_maps = feature_storage["maps"][0]

print("Feature map shape:", feature_maps.shape)


# ================================================
# 6. DISPLAY FEATURE MAPS
# ================================================

num_maps = min(16, feature_maps.shape[0])

fig, axes = plt.subplots(
    4, 4,
    figsize=(10, 10)
)

axes = axes.flatten()

for i in range(16):

    axes[i].axis("off")

    if i < num_maps:

        fmap = feature_maps[i].numpy()

        # Normalize feature map for display
        fmap_min = fmap.min()
        fmap_max = fmap.max()

        fmap = (
            fmap - fmap_min
        ) / (
            fmap_max - fmap_min + 1e-8
        )

        axes[i].imshow(
            fmap,
            cmap="viridis"
        )

        axes[i].set_title(
            f"Feature {i + 1}"
        )

plt.suptitle(
    "MobileNetV2 Feature Maps",
    fontsize=16
)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "feature_maps.png",
    dpi=300
)

plt.show()

print("Feature maps saved successfully!")


# ================================================
# 7. GRAD-CAM IMPLEMENTATION
# ================================================

gradcam_storage = {}


def gradcam_hook(module, inputs, output):

    gradcam_storage["activations"] = output

    output.register_hook(
        lambda grad: gradcam_storage.update(
            {"gradients": grad}
        )
    )


# Use the final convolutional feature layer
target_layer = model.features[-1]

gradcam_handle = target_layer.register_forward_hook(
    gradcam_hook
)


# ================================================
# 8. COMPUTE GRAD-CAM
# ================================================

model.zero_grad(set_to_none=True)

gradcam_predictions = model(input_tensor)

predicted_class = gradcam_predictions.argmax(
    dim=1
).item()

# Target the predicted class
score = gradcam_predictions[0, predicted_class]

# Backpropagate to get gradients
score.backward()

gradients = gradcam_storage["gradients"]

activations = gradcam_storage["activations"]

# Calculate channel-wise importance weights
channel_weights = gradients.mean(
    dim=(2, 3),
    keepdim=True
)

# Weighted combination of feature maps
cam = torch.sum(
    channel_weights * activations,
    dim=1,
    keepdim=True
)

# Apply ReLU
cam = F.relu(cam)

# Resize heatmap to input image size
cam = F.interpolate(
    cam,
    size=(224, 224),
    mode="bilinear",
    align_corners=False
)

# Normalize heatmap
cam = cam[0, 0].detach().cpu()

cam = (
    cam - cam.min()
) / (
    cam.max() - cam.min() + 1e-8
)

gradcam_handle.remove()

cam = cam.numpy()


# ================================================
# 9. DISPLAY GRAD-CAM
# ================================================

fig, axes = plt.subplots(
    1, 2,
    figsize=(12, 5)
)

axes[0].imshow(original_image)

axes[0].set_title("Original Image")

axes[0].axis("off")


axes[1].imshow(original_image)

axes[1].imshow(
    cam,
    cmap="jet",
    alpha=0.45
)

axes[1].set_title(
    f"Grad-CAM: {classes[predicted_class]}"
)

axes[1].axis("off")

plt.suptitle(
    "Grad-CAM Model Explanation",
    fontsize=16
)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "gradcam.png",
    dpi=300
)

plt.show()

print("Grad-CAM saved successfully!")


# ================================================
# 10. FINAL OUTPUT
# ================================================

print("\n================================")
print("VISUALIZATION COMPLETED!")
print("True class:", classes[true_label])
print("Predicted class:", classes[predicted_class])
print("Feature maps saved.")
print("Grad-CAM saved.")
print("================================")
