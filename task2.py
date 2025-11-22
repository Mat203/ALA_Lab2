import numpy as np
import matplotlib.pyplot as plt
from matplotlib.image import imread
from sklearn.decomposition import PCA

image_raw = imread('photo.jpg')
    
plt.figure(figsize=(8, 6))
plt.imshow(image_raw)
plt.title("Original coloured image")
plt.show()

print(f"Sizes of original image: {image_raw.shape}")


# Convert image to black and white

image_sum = image_raw.sum(axis=2)

image_bw = image_sum / image_sum.max()

plt.figure(figsize=(8, 6))
plt.imshow(image_bw, cmap='gray')
plt.title("B/w image")
plt.show()

print(f"Sizes of b/w image: {image_bw.shape}")
print(f"Maximum pixel value after normalization: {image_bw.max()}")


# PCA

pca = PCA()
pca.fit(image_bw)

cumulative_variance = np.cumsum(pca.explained_variance_ratio_)

n_components_95 = 0
for i, variance in enumerate(cumulative_variance):
    if variance >= 0.95:
        n_components_95 = i + 1
        break


print(f"Number of components which describe 95% of dispersion {n_components_95}")

plt.figure(figsize=(10, 6))
plt.title("Cumulative Explained Variance explained by the components")
plt.xlabel("Principal components")
plt.ylabel("Cumulative Explained Variance")
plt.grid(True)
plt.plot(range(1, len(cumulative_variance) + 1), cumulative_variance*100, marker='.', markersize=1, linestyle='-')
plt.axhline(y=95, color='red', linestyle='--')
plt.axvline(x=n_components_95, color='black', linestyle='--')
plt.show()


def reconstruct_image(n_components):
    pca = PCA(n_components=n_components)
    
    pca.fit(image_bw)
    
    compressed_data = pca.transform(image_bw)
    
    reconstructed_img = pca.inverse_transform(compressed_data)
    
    return reconstructed_img

img_reconstructed_95 = reconstruct_image(n_components_95)

plt.figure(figsize=(8, 6))
plt.imshow(img_reconstructed_95, cmap='gray')
plt.title(f"Reconstructed image, {n_components_95} of components,95% dispecrion")
plt.show()


components = [5, 15, 25, 75, 100, 170]
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
axes = axes.flatten() 

for i, n_comp in enumerate(components):
    reconstructed = reconstruct_image(n_comp)
    ax = axes[i]
    ax.imshow(reconstructed, cmap='gray')
    ax.set_title(f"Component: {n_comp}")

fig.suptitle("Reconstructed images", fontsize=16)
plt.show()
