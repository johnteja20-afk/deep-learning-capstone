
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report
import seaborn as sns

# 1. Load Fashion-MNIST dataset
(X_train, y_train), (X_test, y_test) = (
    tf.keras.datasets.fashion_mnist.load_data()
)

# 2. Normalize test images
X_test = X_test.astype("float32") / 255.0

# 3. Reshape test images for CNN
X_test = X_test.reshape(10000, 28, 28, 1)

# 4. Load saved CNN model
model = tf.keras.models.load_model(
    "cnn_fashion_model.keras"
)

# 5. Make predictions
predictions = model.predict(X_test)

# 6. Convert probabilities into class labels
y_pred = np.argmax(predictions, axis=1)

# 7. Class names
class_names = [
    "T-shirt/top", "Trouser", "Pullover",
    "Dress", "Coat", "Sandal", "Shirt",
    "Sneaker", "Bag", "Ankle boot"
]

# 8. Print classification report
print(classification_report(
    y_test,
    y_pred,
    target_names=class_names
))

# 9. Create confusion matrix
cm = confusion_matrix(y_test, y_pred)

# 10. Display confusion matrix
plt.figure(figsize=(10, 8))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names
)

plt.xlabel("Predicted Labels")
plt.ylabel("Actual Labels")
plt.title("CNN Confusion Matrix")
plt.show()
