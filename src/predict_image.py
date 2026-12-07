
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

# Load Fashion-MNIST dataset
(X_train, y_train), (X_test, y_test) = (
    tf.keras.datasets.fashion_mnist.load_data()
)

# Normalize test images
X_test = X_test.astype("float32") / 255.0

# Reshape images for CNN
X_test = X_test.reshape(10000, 28, 28, 1)

# Load trained CNN model
model = tf.keras.models.load_model(
    "cnn_fashion_model.keras"
)

# Clothing class names
class_names = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot"
]

# Select one test image
index = 100

image = X_test[index]

# Make prediction
prediction = model.predict(
    np.expand_dims(image, axis=0),
    verbose=0
)

# Get predicted category
predicted_class = np.argmax(prediction)

# Get confidence
confidence = np.max(prediction) * 100

# Get actual category
actual_class = y_test[index]

# Print results
print("Predicted:", class_names[predicted_class])
print("Actual:", class_names[actual_class])
print("Confidence:", round(confidence, 2), "%")

# Display image
plt.imshow(X_test[index].squeeze(), cmap="gray")
plt.title("Predicted: " + class_names[predicted_class])
plt.axis("off")
plt.show()
