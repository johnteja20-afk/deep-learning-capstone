
import tensorflow as tf

# Load dataset
(X_train, y_train), (X_test, y_test) = (
    tf.keras.datasets.fashion_mnist.load_data()
)

# Normalize pixel values
X_train = X_train.astype("float32") / 255.0
X_test = X_test.astype("float32") / 255.0

# Prepare data for ANN
X_train_ann = X_train.reshape(60000, 784)
X_test_ann = X_test.reshape(10000, 784)

# Prepare data for CNN
X_train_cnn = X_train.reshape(60000, 28, 28, 1)
X_test_cnn = X_test.reshape(10000, 28, 28, 1)

# Print shapes
print("ANN training shape:", X_train_ann.shape)
print("CNN training shape:", X_train_cnn.shape)
print("Testing labels shape:", y_test.shape)
