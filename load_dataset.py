
import tensorflow as tf
import matplotlib.pyplot as plt

# Load Fashion-MNIST dataset
fashion_mnist = tf.keras.datasets.fashion_mnist

# Split data into training and testing sets
(X_train, y_train), (X_test, y_test) = fashion_mnist.load_data()

# Display dataset information
print("Training images:", X_train.shape)
print("Training labels:", y_train.shape)

print("Testing images:", X_test.shape)
print("Testing labels:", y_test.shape)
