from locust import HttpUser, task, between
from pathlib import Path
import random
import mimetypes


# Get the project root directory
PROJECT_ROOT = Path(__file__).resolve().parent

# Location of our independent test images
TEST_DATASET = PROJECT_ROOT / "test_dataset"


# Collect all available animal images
IMAGE_FILES = []

for animal_folder in TEST_DATASET.iterdir():

    if animal_folder.is_dir():

        for image_path in animal_folder.iterdir():

            if image_path.suffix.lower() in [".jpg", ".jpeg", ".png"]:
                IMAGE_FILES.append(image_path)


# Check whether images are available
if not IMAGE_FILES:
    raise RuntimeError(f"No images found in {TEST_DATASET}")


# Define simulated user behaviour
class AnimalClassificationUser(HttpUser):

    # Wait between 1 and 2 seconds before repeating a task
    wait_time = between(0.1, 0.3)

    @task
    def predict_animal(self):

        # Randomly select an animal image
        image_path = random.choice(IMAGE_FILES)

        # Identify the image content type
        content_type = mimetypes.guess_type(image_path.name)[0]

        if content_type is None:
            content_type = "application/octet-stream"

        # Open and upload the image
        with open(image_path, "rb") as image:

            response = self.client.post(
                "/predict",
                files={
                    "file": (
                        image_path.name,
                        image,
                        content_type
                    )
                },
                name="/predict"
            )

        # Validate the API response
        if response.status_code == 200:

            try:
                result = response.json()

                prediction = result.get("prediction", {})

                if (
                    prediction.get("predicted_animal")
                    in ["chimpanzee", "crow", "goldfish", "hare"]
                    and isinstance(prediction.get("confidence"), (int, float))
                ):
                    response.success()

                else:
                    response.failure("Invalid prediction response")

            except ValueError:
                response.failure("Response is not valid JSON")

        else:
            response.failure(f"HTTP Error: {response.status_code}")