import random
from pathlib import Path
from collections import defaultdict

from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset


# ==========================================
# 1. DATASET PATH
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent

DATASET_PATH = PROJECT_ROOT / "dataset_v2"


# ==========================================
# 2. TRAINING TRANSFORM
# ==========================================

train_transform = transforms.Compose([

    transforms.Lambda(
        lambda img: img.convert("RGB")
    ),

    transforms.Resize((128, 128)),

    # Randomly flip images horizontally
    transforms.RandomHorizontalFlip(p=0.5),

    # Slight image rotation
    transforms.RandomRotation(degrees=10),

    # Small colour variations
    transforms.ColorJitter(
        brightness=0.1,
        contrast=0.1,
        saturation=0.1
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=(0.5, 0.5, 0.5),
        std=(0.5, 0.5, 0.5)
    )

])


# ==========================================
# 3. VALIDATION TRANSFORM
# ==========================================

val_transform = transforms.Compose([

    transforms.Lambda(
        lambda img: img.convert("RGB")
    ),

    transforms.Resize((128, 128)),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=(0.5, 0.5, 0.5),
        std=(0.5, 0.5, 0.5)
    )

])


# ==========================================
# 4. LOAD DATASETS
# ==========================================

train_full_dataset = datasets.ImageFolder(
    root=str(DATASET_PATH),
    transform=train_transform
)

val_full_dataset = datasets.ImageFolder(
    root=str(DATASET_PATH),
    transform=val_transform
)


# Ensure both datasets have identical ordering

if train_full_dataset.samples != val_full_dataset.samples:

    raise RuntimeError(
        "Training and validation dataset ordering mismatch."
    )


# ==========================================
# 5. GROUP IMAGES BY CLASS
# ==========================================

class_indices = defaultdict(list)

for index, (_, label) in enumerate(train_full_dataset.samples):

    class_indices[label].append(index)


# ==========================================
# 6. TRAIN / VALIDATION SPLIT
# ==========================================

random_generator = random.Random(42)

train_indices = []
val_indices = []

for label, indices in class_indices.items():

    random_generator.shuffle(indices)

    split_index = int(0.8 * len(indices))

    train_indices.extend(indices[:split_index])

    val_indices.extend(indices[split_index:])


# ==========================================
# 7. CREATE SUBSETS
# ==========================================

train_dataset = Subset(
    train_full_dataset,
    train_indices
)

val_dataset = Subset(
    val_full_dataset,
    val_indices
)


# ==========================================
# 8. CREATE DATALOADERS
# ==========================================

train_loader = DataLoader(
    train_dataset,
    batch_size=16,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=16,
    shuffle=False,
    num_workers=0
)


# ==========================================
# 9. DISPLAY DATASET INFORMATION
# ==========================================

print("\nDATASET INFORMATION")

print("Total images:", len(train_full_dataset))

print("Training images:", len(train_dataset))

print("Validation images:", len(val_dataset))

print("Classes:", train_full_dataset.classes)


for label, class_name in enumerate(train_full_dataset.classes):

    training_count = sum(
        1 for index in train_indices
        if train_full_dataset.samples[index][1] == label
    )

    validation_count = sum(
        1 for index in val_indices
        if val_full_dataset.samples[index][1] == label
    )

    print(
        f"{class_name}: "
        f"{training_count} training, "
        f"{validation_count} validation"
    )