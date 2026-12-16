
import tensorflow as tf
import matplotlib.pyplot as plt

# Step 1: Load Fashion-MNIST dataset
(X_train, y_train), (X_test, y_test) = (
    tf.keras.datasets.fashion_mnist.load_data()
)

# Step 2: Normalize images
X_train = X_train.astype("float32") / 255.0
X_test = X_test.astype("float32") / 255.0

# Step 3: Reshape images for CNN
X_train = X_train.reshape(60000, 28, 28, 1)
X_test = X_test.reshape(10000, 28, 28, 1)

# Step 4: Build CNN model
model = tf.keras.Sequential([

    # First convolution layer
    tf.keras.layers.Conv2D(
        32,
        kernel_size=(3, 3),
        activation="relu",
        input_shape=(28, 28, 1)
    ),

    # First pooling layer
    tf.keras.layers.MaxPooling2D(pool_size=(2, 2)),

    # Second convolution layer
    tf.keras.layers.Conv2D(
        64,
        kernel_size=(3, 3),
        activation="relu"
    ),

    # Second pooling layer
    tf.keras.layers.MaxPooling2D(pool_size=(2, 2)),

    # Flatten layer
    tf.keras.layers.Flatten(),

    # Dense layer
    tf.keras.layers.Dense(128, activation="relu"),

    # Output layer
    tf.keras.layers.Dense(10, activation="softmax")
])

# Step 5: Compile model
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# Step 6: Display model summary
model.summary()

# Step 7: Train model
history = model.fit(
    X_train,
    y_train,
    epochs=10,
    batch_size=32,
    validation_split=0.2
)

# Step 8: Evaluate model
test_loss, test_accuracy = model.evaluate(
    X_test,
    y_test
)

print("CNN Test Accuracy:", test_accuracy)

# Step 9: Save trained model
model.save("cnn_fashion_model.keras")
