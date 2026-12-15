
import tensorflow as tf
from tensorflow.keras import layers, models
from pathlib import Path
import json

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 10

# Dataset paths
train_path = "dataset/processed/pest/train"
val_path = "dataset/processed/pest/val"
test_path = "dataset/processed/pest/test"

# Load training dataset
train_data = tf.keras.utils.image_dataset_from_directory(
    train_path,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int"
)

# Load validation dataset
val_data = tf.keras.utils.image_dataset_from_directory(
    val_path,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int"
)

# Load testing dataset
test_data = tf.keras.utils.image_dataset_from_directory(
    test_path,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=False
)

# Get class names
class_names = train_data.class_names

print("Pest Classes:", class_names)

# Normalize images
normalization = layers.Rescaling(1./255)

train_data = train_data.map(
    lambda x, y: (normalization(x), y)
)

val_data = val_data.map(
    lambda x, y: (normalization(x), y)
)

test_data = test_data.map(
    lambda x, y: (normalization(x), y)
)

# Improve performance
AUTOTUNE = tf.data.AUTOTUNE

train_data = train_data.prefetch(AUTOTUNE)
val_data = val_data.prefetch(AUTOTUNE)
test_data = test_data.prefetch(AUTOTUNE)

# Build CNN model
model = models.Sequential([

    layers.Input(shape=(224, 224, 3)),

    layers.Conv2D(32, (3, 3), activation="relu"),
    layers.MaxPooling2D(2, 2),

    layers.Conv2D(64, (3, 3), activation="relu"),
    layers.MaxPooling2D(2, 2),

    layers.Conv2D(128, (3, 3), activation="relu"),
    layers.MaxPooling2D(2, 2),

    layers.Flatten(),

    layers.Dense(128, activation="relu"),

    layers.Dropout(0.5),

    layers.Dense(len(class_names), activation="softmax")
])

# Compile model
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# Display model
model.summary()

# Train model
history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=EPOCHS
)

# Evaluate model
test_loss, test_accuracy = model.evaluate(test_data)

print("\nPest Model Test Accuracy:", round(test_accuracy * 100, 2), "%")

# Create model folder
Path("model").mkdir(exist_ok=True)

# Save trained model
model.save("model/pest_detection_model.keras")

# Save class names
with open("model/pest_class_names.json", "w") as file:
    json.dump(class_names, file)

print("\nPest model saved successfully!")
