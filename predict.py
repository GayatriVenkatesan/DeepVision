
import torch
from torchvision import transforms
from PIL import Image
import sys
from pathlib import Path

from model import AnimalCNN


# 1. Define the four animal classes
class_names = ['bird', 'cat', 'dog', 'fish']


# 2. Define image preprocessing
transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=(0.5, 0.5, 0.5),
        std=(0.5, 0.5, 0.5)
    )
])


# 3. Load the trained CNN model
model = AnimalCNN()

model.load_state_dict(
    torch.load(
        "/app/animal_cnn.pth",
        map_location="cpu",
        weights_only=True
    )
)

model.eval()


# 4. Define single-image prediction function
def predict_animal(image_path):

    try:
        # Open the input image
        image = Image.open(image_path).convert("RGB")

        # Preprocess the image
        image = transform(image)

        # Add batch dimension
        image = image.unsqueeze(0)

        # Perform prediction
        with torch.no_grad():

            outputs = model(image)

            probabilities = torch.softmax(outputs, dim=1)

            confidence, predicted_class = torch.max(
                probabilities, dim=1
            )

        # Get predicted animal and confidence
        animal = class_names[predicted_class.item()]

        confidence_score = confidence.item() * 100

        # Display prediction result
        print("\n========================================")
        print("          IMAGE CLASSIFICATION")
        print("========================================")

        print(f"Given Image       : {Path(image_path).name}")
        print(f"Predicted Animal  : {animal.capitalize()}")
        print(f"Confidence        : {confidence_score:.2f}%")

        print("========================================")

    except FileNotFoundError:
        print("Error: Image file not found.")

    except Exception as error:
        print(f"Error processing image: {error}")


# 5. Accept one image path from the terminal
if len(sys.argv) == 2:

    image_path = sys.argv[1]

    predict_animal(image_path)

else:

    print("Please provide exactly one image path.")
    print("Usage: python predict.py <image_path>")
