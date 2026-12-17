import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from pathlib import Path

from model import AnimalCNN


# ==========================================
# 1. CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent

MODEL_PATH = PROJECT_ROOT / "animal_cnn_v2_best_accuracy.pth"

TEST_PATH = PROJECT_ROOT / "test_dataset"

CLASS_NAMES = [
    "chimpanzee",
    "crow",
    "goldfish",
    "hare"
]

NUM_CLASSES = len(CLASS_NAMES)


# ==========================================
# 2. IMAGE PREPROCESSING
# ==========================================

transform = transforms.Compose([

    transforms.Lambda(lambda img: img.convert("RGB")),

    transforms.Resize((128, 128)),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=(0.5, 0.5, 0.5),
        std=(0.5, 0.5, 0.5)
    )

])


# ==========================================
# 3. LOAD TEST DATASET
# ==========================================

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH}"
    )

if not TEST_PATH.exists():
    raise FileNotFoundError(
        f"Test dataset not found: {TEST_PATH}"
    )


test_dataset = datasets.ImageFolder(
    root=str(TEST_PATH),
    transform=transform
)

if test_dataset.classes != CLASS_NAMES:
    raise ValueError(
        f"Class mismatch! Found: {test_dataset.classes}"
    )

if len(test_dataset) == 0:
    raise ValueError("No test images found!")


test_loader = DataLoader(
    test_dataset,
    batch_size=4,
    shuffle=False,
    num_workers=0
)


print("\n========== TEST DATASET ==========")

print("Total test images:", len(test_dataset))

print("Classes:", test_dataset.classes)

for class_name in CLASS_NAMES:

    class_count = sum(
        1 for _, label in test_dataset.samples
        if test_dataset.classes[label] == class_name
    )

    print(f"{class_name}: {class_count} images")


# ==========================================
# 4. LOAD TRAINED CNN MODEL
# ==========================================

model = AnimalCNN()

model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=True
    )
)

model.eval()

print("\nCNN model loaded successfully!")


# ==========================================
# 5. INITIALIZE EVALUATION
# ==========================================

correct = 0
total = 0

class_correct = [0] * NUM_CLASSES
class_total = [0] * NUM_CLASSES

confusion_matrix = [
    [0 for _ in range(NUM_CLASSES)]
    for _ in range(NUM_CLASSES)
]


# ==========================================
# 6. RUN PREDICTIONS
# ==========================================

print("\n========== INDIVIDUAL PREDICTIONS ==========\n")

sample_index = 0

with torch.inference_mode():

    for images, labels in test_loader:

        outputs = model(images)

        probabilities = torch.softmax(outputs, dim=1)

        confidence, predicted = torch.max(
            probabilities,
            dim=1
        )

        for i in range(len(labels)):

            actual_class = labels[i].item()

            predicted_class = predicted[i].item()

            score = confidence[i].item() * 100

            actual_name = CLASS_NAMES[actual_class]

            predicted_name = CLASS_NAMES[predicted_class]

            is_correct = actual_class == predicted_class

            if is_correct:
                correct += 1
                class_correct[actual_class] += 1

            total += 1

            class_total[actual_class] += 1

            confusion_matrix[actual_class][predicted_class] += 1

            filename = test_dataset.samples[sample_index][0]

            status = "CORRECT" if is_correct else "WRONG"

            print(
                f"{Path(filename).name:25} "
                f"Actual: {actual_name:12} "
                f"Predicted: {predicted_name:12} "
                f"Confidence: {score:6.2f}% "
                f"{status}"
            )

            sample_index += 1


# ==========================================
# 7. OVERALL TEST ACCURACY
# ==========================================

overall_accuracy = (correct / total) * 100

print("\n========== OVERALL RESULTS ==========")

print("Total images:", total)

print("Correct predictions:", correct)

print("Incorrect predictions:", total - correct)

print(f"TEST ACCURACY: {overall_accuracy:.2f}%")


# ==========================================
# 8. CLASS-WISE ACCURACY
# ==========================================

print("\n========== CLASS-WISE ACCURACY ==========")

for i, class_name in enumerate(CLASS_NAMES):

    accuracy = (
        class_correct[i] / class_total[i] * 100
        if class_total[i] > 0
        else 0
    )

    print(
        f"{class_name.capitalize():12} : "
        f"{class_correct[i]}/{class_total[i]} "
        f"({accuracy:.2f}%)"
    )


# ==========================================
# 9. CONFUSION MATRIX
# ==========================================

print("\n========== CONFUSION MATRIX ==========")

print("Rows = Actual | Columns = Predicted\n")

print(f"{'Actual':15}", end="")

for name in CLASS_NAMES:
    print(f"{name:15}", end="")

print()

for i, row in enumerate(confusion_matrix):

    print(f"{CLASS_NAMES[i]:15}", end="")

    for value in row:
        print(f"{value:<15}", end="")

    print()


# ==========================================
# 10. PRECISION, RECALL AND F1-SCORE
# ==========================================

print("\n========== CLASSIFICATION METRICS ==========")

for i, class_name in enumerate(CLASS_NAMES):

    true_positive = confusion_matrix[i][i]

    false_positive = sum(
        confusion_matrix[row][i]
        for row in range(NUM_CLASSES)
        if row != i
    )

    false_negative = sum(confusion_matrix[i]) - true_positive

    precision = (
        true_positive / (true_positive + false_positive)
        if (true_positive + false_positive) > 0
        else 0
    )

    recall = (
        true_positive / (true_positive + false_negative)
        if (true_positive + false_negative) > 0
        else 0
    )

    f1_score = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0
    )

    print(f"\n{class_name.capitalize()}")

    print(f"Precision : {precision * 100:.2f}%")

    print(f"Recall    : {recall * 100:.2f}%")

    print(f"F1-Score  : {f1_score * 100:.2f}%")


# ==========================================
# 11. EVALUATION COMPLETED
# ==========================================

print("\n========== EVALUATION COMPLETED ==========")

print("Model:", MODEL_PATH.name)

print("Dataset: Independent Test Dataset")

print("Total classes:", NUM_CLASSES)