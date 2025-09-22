from skimage.feature import hog
from skimage import color, io
from sklearn.feature_selection import VarianceThreshold
import matplotlib.pyplot as plt
import numpy as np
 
image = io.imread("6d056d3f-75e4-4728-aa64-d12e0570dcdd.jpeg")          
gray_image = color.rgb2gray(image)                                     
 
features, hog_image = hog(gray_image,
                          pixels_per_cell=(8, 8),
                          cells_per_block=(2, 2),
                          visualize=True,
                          feature_vector=True)
 
plt.imshow(hog_image, cmap='gray')
plt.title("HOG Feature Visualization")
plt.axis('off')
plt.show()
 
X = features.reshape(1, -1)  
 
selector = VarianceThreshold(threshold=0.01)
X_selected = selector.fit_transform(X)
 
print(f"Original number of features: {X.shape[1]}")
print(f"Number of features after selection: {X_selected.shape[1]}")
