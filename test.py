import torch
import torch.nn as nn

from torchvision.datasets import OxfordIIITPet
from torchvision import transforms, models

from torch.utils.data import DataLoader

# -----------------------------
# Device
# -----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Using device:", device)

# -----------------------------
# Image transforms
# -----------------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# -----------------------------
# Load test dataset
# -----------------------------
test_dataset = OxfordIIITPet(
    root="data",
    split="test",
    target_types="category",
    download=True,
    transform=transform
)

# -----------------------------
# Test DataLoader
# -----------------------------
test_loader = DataLoader(
    test_dataset,
    batch_size=32,
    shuffle=False
)

# -----------------------------
# Load model
# -----------------------------
model = models.resnet18(weights=None)

# Replace final layer
model.fc = nn.Linear(model.fc.in_features, 37)

# Load trained weights
model.load_state_dict(
    torch.load("best_model.pth", map_location=device)
)

model = model.to(device)

# -----------------------------
# Evaluation mode
# -----------------------------
model.eval()

# -----------------------------
# Testing loop
# -----------------------------
correct = 0
total = 0

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)

        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)

        correct += (predicted == labels).sum().item()

# -----------------------------
# Final accuracy
# -----------------------------
accuracy = 100 * correct / total

print(f"Test Accuracy: {accuracy:.2f}%")