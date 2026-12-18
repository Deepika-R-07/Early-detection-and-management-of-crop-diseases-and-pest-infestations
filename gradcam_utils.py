
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image


def generate_gradcam(model, image_array, output_path):

    # Build model if required
    model(tf.zeros((1, 224, 224, 3)))

    # Find the last convolution layer
    last_conv_layer = [
        layer for layer in model.layers
        if isinstance(layer, tf.keras.layers.Conv2D)
    ][-1]

    # Create Grad-CAM model
    grad_model = tf.keras.Model(
        inputs=model.inputs,
        outputs=[
            last_conv_layer.output,
            model.outputs[0]
        ]
    )

    # Calculate gradients
    with tf.GradientTape() as tape:

        conv_output, predictions = grad_model(
            [image_array],
            training=False
        )

        predicted_index = tf.argmax(predictions[0])
        class_score = predictions[:, predicted_index]

    gradients = tape.gradient(class_score, conv_output)

    # Calculate heatmap
    weights = tf.reduce_mean(
        gradients,
        axis=(0, 1, 2)
    )

    heatmap = tf.reduce_sum(
        conv_output[0] * weights,
        axis=-1
    )

    heatmap = tf.maximum(heatmap, 0)

    heatmap = heatmap / (
        tf.reduce_max(heatmap) + 1e-8
    )

    # Convert heatmap into colored image
    heatmap = tf.image.resize(
        heatmap[..., tf.newaxis],
        (224, 224)
    ).numpy().squeeze()

    colored_heatmap = plt.colormaps["jet"](heatmap)[:, :, :3]

    colored_heatmap = (colored_heatmap * 255).astype(np.uint8)

    heatmap_image = Image.fromarray(colored_heatmap)

    # Original image
    original_image = Image.fromarray(
        (image_array[0] * 255).astype(np.uint8)
    )

    # Combine original image and heatmap
    original_image = original_image.convert("RGB")
    heatmap_image = heatmap_image.convert("RGB")

    result_image = Image.blend(
        original_image,
        heatmap_image,
        alpha=0.4
    )

    # Save Grad-CAM result
    result_image.save(output_path)

    return output_path
