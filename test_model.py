import torch
from model import AnimalCNN

# Create CNN model
model = AnimalCNN()

# Create a sample batch of 16 images
sample_input = torch.randn(16, 3, 128, 128)

# Pass images through the CNN
output = model(sample_input)

print("Input shape:", sample_input.shape)
print("Output shape:", output.shape)
print("Model test successful!")