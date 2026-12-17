import torch
from torchvision import transforms
from PIL import Image
from pathlib import Path

from model import AnimalCNN


# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[3]

# Model class names (must match training order)
CLASS_NAMES = ["chimpanzee", "crow", "goldfish", "hare"]


# Image preprocessing
transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=(0.5, 0.5, 0.5),
        std=(0.5, 0.5, 0.5)
    )
])


class PredictionService:

    def __init__(self):

        self.model = AnimalCNN()

        model_path = PROJECT_ROOT / "animal_cnn_v2_best_accuracy.pth"

        self.model.load_state_dict(
            torch.load(
                model_path,
                map_location="cpu",
                weights_only=True
            )
        )

        self.model.eval()

    def predict(self, image: Image.Image):

        image = image.convert("RGB")

        image_tensor = transform(image)

        image_tensor = image_tensor.unsqueeze(0)

        with torch.inference_mode():

            outputs = self.model(image_tensor)

            probabilities = torch.softmax(outputs, dim=1)

            confidence, predicted_class = torch.max(
                probabilities, dim=1
            )

        animal = CLASS_NAMES[predicted_class.item()]

        confidence_score = confidence.item() * 100

        return {
            "predicted_animal": animal,
            "confidence": round(confidence_score, 2)
        }