import torch
import torch.nn as nn


class AnimalCNN(nn.Module):

    def __init__(self):
        super(AnimalCNN, self).__init__()

        # Convolutional feature extraction
        self.features = nn.Sequential(

            # First convolution block
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),

            # Second convolution block
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),

            # Third convolution block
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2)
        )

        # Classification layers
        self.classifier = nn.Sequential(

            nn.Flatten(),

            nn.Linear(64 * 16 * 16, 128),
            nn.ReLU(),

            nn.Linear(128, 4)
        )

    def forward(self, x):

        x = self.features(x)

        x = self.classifier(x)

        return x
    