
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import json
from pathlib import Path

# Load trained model
model = tf.keras.models.load_model(
    "model/crop_disease_model.keras"
)

# Build model before accessing its outputs
model(tf.zeros((1, 224, 224, 3)))

# Load class names
with open("model/class_names.json", "r") as f:
    class_names = json.load(f)

# Find a test image
test_folder = Path("dataset/processed/disease/test")

image_path = next(
    p for p in test_folder.rglob("*")
    if p.suffix.lower() in [".jpg", ".jpeg", ".png"]
)

# Load image
image = tf.keras.utils.load_img(
    image_path,
    target_size=(224, 224)
)

image_array = tf.keras.utils.img_to_array(image)
input_image = np.expand_dims(image_array / 255.0, axis=0)

# Last convolution layer
last_conv_layer = [
    layer for layer in model.layers
    if isinstance(layer, tf.keras.layers.Conv2D)
][-1]

# Create Grad-CAM model
grad_model = tf.keras.Model(
    inputs=model.inputs,
    outputs=[last_conv_layer.output, model.outputs[0]]
)

# Calculate gradients
with tf.GradientTape() as tape:
    conv_output, predictions = grad_model(input_image)
    predicted_index = tf.argmax(predictions[0])
    class_score = predictions[:, predicted_index]

gradients = tape.gradient(class_score, conv_output)

weights = tf.reduce_mean(
    gradients,
    axis=(0, 1, 2)
)

heatmap = tf.reduce_sum(
    conv_output[0] * weights,
    axis=-1
)

heatmap = tf.maximum(heatmap, 0)
heatmap = heatmap / (tf.reduce_max(heatmap) + 1e-8)

# Display original and heatmap
plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.imshow(image)
plt.title("Original Leaf Image")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(image)
plt.imshow(
    tf.image.resize(
        heatmap[..., tf.newaxis],
        (224, 224)
    ).numpy().squeeze(),
    cmap="jet",
    alpha=0.4
)
plt.title("Grad-CAM Result")
plt.axis("off")

plt.tight_layout()

plt.savefig("model/gradcam_result.png")
plt.show()

print("Predicted Disease:", class_names[int(predicted_index)])
print("Grad-CAM completed successfully!")
