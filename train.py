import torch
import torch.nn as nn
import torch.optim as optim

from pathlib import Path

from model import AnimalCNN
from dataset_loader import train_loader, val_loader


# ==========================================
# 1. CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent

# New checkpoint files to preserve previous models
LOSS_MODEL_PATH = PROJECT_ROOT / "animal_cnn_v2_best_loss.pth"

ACCURACY_MODEL_PATH = PROJECT_ROOT / "animal_cnn_v2_best_accuracy.pth"

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

epochs = 30


# ==========================================
# 2. CREATE CNN MODEL
# ==========================================

model = AnimalCNN().to(device)


# ==========================================
# 3. LOSS FUNCTION
# ==========================================

criterion = nn.CrossEntropyLoss()


# ==========================================
# 4. OPTIMIZER
# ==========================================

optimizer = optim.Adam(
    model.parameters(),
    lr=0.001
)


# ==========================================
# 5. LEARNING RATE SCHEDULER
# ==========================================

scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=0.5,
    patience=3
)


print("\nImproved CNN model created successfully!")

print("Device:", device)

print("Loss function:", criterion)

print("Optimizer:", optimizer)

print("Initial Learning Rate:", optimizer.param_groups[0]["lr"])

print("Epochs:", epochs)


# ==========================================
# 6. BEST MODEL TRACKING
# ==========================================

best_val_loss = float("inf")

best_val_accuracy = -1

best_accuracy_loss = float("inf")

best_loss_epoch = 0

best_accuracy_epoch = 0


# ==========================================
# 7. TRAINING LOOP
# ==========================================

for epoch in range(epochs):

    # --------------------------------------
    # TRAINING
    # --------------------------------------

    model.train()

    running_loss = 0.0

    train_correct = 0

    train_total = 0


    for images, labels in train_loader:

        images = images.to(device)

        labels = labels.to(device)


        # Clear previous gradients

        optimizer.zero_grad()


        # Forward propagation

        outputs = model(images)


        # Calculate loss

        loss = criterion(outputs, labels)


        # Backpropagation

        loss.backward()


        # Update model weights

        optimizer.step()


        running_loss += loss.item() * labels.size(0)


        # Calculate training accuracy

        _, predicted = torch.max(outputs, 1)

        train_total += labels.size(0)

        train_correct += (predicted == labels).sum().item()


    average_train_loss = running_loss / train_total

    train_accuracy = (train_correct / train_total) * 100


    # --------------------------------------
    # VALIDATION
    # --------------------------------------

    model.eval()

    validation_loss = 0.0

    correct = 0

    total = 0


    with torch.inference_mode():

        for images, labels in val_loader:

            images = images.to(device)

            labels = labels.to(device)


            # Forward propagation

            outputs = model(images)


            # Calculate validation loss

            loss = criterion(outputs, labels)

            validation_loss += loss.item() * labels.size(0)


            # Calculate validation predictions

            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)

            correct += (predicted == labels).sum().item()


    average_val_loss = validation_loss / total

    val_accuracy = (correct / total) * 100


    # --------------------------------------
    # UPDATE LEARNING RATE
    # --------------------------------------

    scheduler.step(average_val_loss)


    # --------------------------------------
    # DISPLAY RESULTS
    # --------------------------------------

    current_lr = optimizer.param_groups[0]["lr"]

    print(f"\nEpoch [{epoch + 1}/{epochs}]")

    print(f"Training Loss: {average_train_loss:.4f}")

    print(f"Training Accuracy: {train_accuracy:.2f}%")

    print(f"Validation Loss: {average_val_loss:.4f}")

    print(f"Validation Accuracy: {val_accuracy:.2f}%")

    print(f"Learning Rate: {current_lr:.6f}")


    # --------------------------------------
    # SAVE BEST MODEL BY VALIDATION LOSS
    # --------------------------------------

    if average_val_loss < best_val_loss:

        best_val_loss = average_val_loss

        best_loss_epoch = epoch + 1

        torch.save(
            model.state_dict(),
            LOSS_MODEL_PATH
        )

        print("Best validation-loss checkpoint saved!")


    # --------------------------------------
    # SAVE BEST MODEL BY VALIDATION ACCURACY
    # --------------------------------------

    if (
        val_accuracy > best_val_accuracy
        or (
            val_accuracy == best_val_accuracy
            and average_val_loss < best_accuracy_loss
        )
    ):

        best_val_accuracy = val_accuracy

        best_accuracy_loss = average_val_loss

        best_accuracy_epoch = epoch + 1

        torch.save(
            model.state_dict(),
            ACCURACY_MODEL_PATH
        )

        print("Best validation-accuracy checkpoint saved!")


# ==========================================
# 8. FINAL TRAINING SUMMARY
# ==========================================

print("\n========== TRAINING COMPLETED ==========")

print(
    f"Best validation loss: {best_val_loss:.4f} "
    f"(Epoch {best_loss_epoch})"
)

print(
    f"Best validation accuracy: {best_val_accuracy:.2f}% "
    f"(Epoch {best_accuracy_epoch})"
)
print("\nSaved model checkpoints:")
print(LOSS_MODEL_PATH)
print(ACCURACY_MODEL_PATH)
print("\nTraining process completed successfully!")