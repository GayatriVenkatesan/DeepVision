from pathlib import Path
from PIL import Image
import random
import shutil

# Source and destination folders
SOURCE_PATH = Path("/app/raw_dataset/animals/animals")
DESTINATION_PATH = Path("/app/dataset")

# Only the four required categories
categories = {
    "bird": "crow",
    "cat": "cat",
    "dog": "dog",
    "fish": "goldfish"
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
IMAGES_PER_CATEGORY = 50

random_generator = random.Random(42)

for category, species in categories.items():

    source_folder = SOURCE_PATH / species
    destination_folder = DESTINATION_PATH / category

    destination_folder.mkdir(parents=True, exist_ok=True)

    # Find readable images
    valid_images = []

    for image_path in source_folder.iterdir():

        if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        try:
            with Image.open(image_path) as img:
                img.verify()

            valid_images.append(image_path)

        except Exception:
            print(f"Skipping invalid image: {image_path.name}")

    if len(valid_images) < IMAGES_PER_CATEGORY:
        raise ValueError(
            f"Not enough valid images in {species}: {len(valid_images)}"
        )

    # Randomly select 50 images
    selected_images = random_generator.sample(
        valid_images, IMAGES_PER_CATEGORY
    )

    # Copy selected images
    for index, image_path in enumerate(selected_images, start=1):

        new_filename = f"{category}_{index:03d}{image_path.suffix.lower()}"

        shutil.copy2(
            image_path,
            destination_folder / new_filename
        )

    print(f"{category}: {len(selected_images)} images copied")

print("\nDataset preparation completed!")