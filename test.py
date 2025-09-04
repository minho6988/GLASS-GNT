import numpy as np
import torch
import torch.nn.functional as F

from PIL import Image

import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.datasets import load_digits


# Load sample data (digits dataset) - test
# digits = load_digits()
# X = digits.data
# y = digits.target
# 
# # Perform t-SNE
# tsne = TSNE(n_components=2, random_state=42)
# X_tsne = tsne.fit_transform(X)
# 
# # Plot the results
# plt.figure(figsize=(10, 6))
# scatter = plt.scatter(X_tsne[:, 0], X_tsne[:, 1], c=y, cmap='viridis', s=50)
# plt.colorbar(scatter)
# plt.title('t-SNE visualization of digits dataset')
# plt.xlabel('t-SNE component 1')
# plt.ylabel('t-SNE component 2')
# plt.show()

def create_gabor_kernel(ksize, sigma, theta, lambd, gamma, psi):
    # Create a Gabor kernel using numpy
    y, x = np.meshgrid(np.linspace(-1, 1, ksize), np.linspace(-1, 1, ksize))
    rotx = x * np.cos(theta) + y * np.sin(theta)
    roty = -x * np.sin(theta) + y * np.cos(theta)
    g = np.exp(-0.5 * (rotx ** 2 + gamma ** 2 * roty ** 2) / sigma ** 2)
    g *= np.cos(2 * np.pi * rotx / lambd + psi)
    return torch.tensor(g, dtype=torch.float32)


def gabor_filter(image, ksize=11, sigma=5, lambd=5, gamma=0.5, psi=0):
    channels, rows, cols = image.shape
    gabor_filter_image = torch.zeros_like(image, dtype=torch.float32)

    for theta in np.linspace(0, np.pi, 8):  # 8 orientations
        gabor_kernel = create_gabor_kernel(ksize, sigma, theta, lambd, gamma, psi)
        gabor_kernel = gabor_kernel.unsqueeze(0).unsqueeze(0)  # Add batch and channel dimensions

        for c in range(channels):
            filtered_image = F.conv2d(image[c].unsqueeze(0).unsqueeze(0).float(), gabor_kernel, padding=ksize // 2)
            gabor_filter_image[c] += filtered_image.squeeze(0).squeeze(0)

    min_value = gabor_filter_image.min()
    max_value = gabor_filter_image.max()

    filtered_image_tensor = (gabor_filter_image - min_value) / (max_value - min_value) * 255

    filtered_image_array = filtered_image_tensor.permute(1, 2, 0).numpy().astype(np.uint8)
    filtered_image = Image.fromarray(filtered_image_array)
    
    return filtered_image


# Example usage with an RGB image
image = Image.open("input.png")

# Convert to tensor and permute to [C, H, W]
image_tensor = torch.tensor(np.array(image), dtype=torch.float32).permute(2, 0, 1)

# Apply Gabor filter
filtered_image = gabor_filter(image_tensor)

# Convert back to image format


# Save the filtered image
filtered_image.save("filtered.png")
