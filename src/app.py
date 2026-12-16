
import tensorflow as tf
import numpy as np
import gradio as gr

# 1. Load trained CNN model
model = tf.keras.models.load_model(
    "cnn_fashion_model.keras"
)

# 2. Clothing categories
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

# 3. Prediction function
def predict_image(image):

    # Convert image to grayscale
    image = image.convert("L")

    # Resize image to 28 x 28
    image = image.resize((28, 28))

    # Convert image into NumPy array
    image = np.array(image)

    # Normalize pixel values
    image = image.astype("float32") / 255.0

    # Reshape image for CNN
    image = image.reshape(1, 28, 28, 1)

    # Make prediction
    predictions = model.predict(image, verbose=0)[0]

    # Prepare category probabilities
    results = {
        class_names[i]: float(predictions[i])
        for i in range(10)
    }

    return results


# 4. Create Gradio interface
app = gr.Interface(
    fn=predict_image,
    inputs=gr.Image(type="pil", label="Upload Clothing Image"),
    outputs=gr.Label(num_top_classes=3, label="Prediction"),
    title="Fashion-MNIST Clothing Classifier",
    description="Upload a clothing image to see the CNN prediction."
)

# 5. Launch application
app.launch()
