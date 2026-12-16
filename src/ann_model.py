
import tensorflow as tf

# Load Fashion-MNIST dataset
(X_train, y_train), (X_test, y_test) = (
    tf.keras.datasets.fashion_mnist.load_data()
)

# Normalize pixel values
X_train = X_train.astype("float32") / 255.0
X_test = X_test.astype("float32") / 255.0

# Flatten images for ANN
X_train = X_train.reshape(60000, 784)
X_test = X_test.reshape(10000, 784)

# Build ANN model
model = tf.keras.Sequential([

    # Input layer and first hidden layer
    tf.keras.layers.Dense(128, activation="relu",
                          input_shape=(784,)),

    # Second hidden layer
    tf.keras.layers.Dense(64, activation="relu"),

    # Output layer
    tf.keras.layers.Dense(10, activation="softmax")
])

# Compile model
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# Display model architecture
model.summary()

# Train model
history = model.fit(
    X_train,
    y_train,
    epochs=10,
    batch_size=32,
    validation_split=0.2
)

# Evaluate model
test_loss, test_accuracy = model.evaluate(X_test, y_test)

print("Test Accuracy:", test_accuracy)
