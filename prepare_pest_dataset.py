
import random
import shutil
from pathlib import Path

# Dataset paths
pest_source = Path(
    "dataset/raw/pest/Tomato_Spider_mites_Two_spotted_spider_mite"
)

healthy_sources = [
    Path("dataset/raw/disease/Tomato_healthy"),
    Path("dataset/raw/disease/Pepper__bell___healthy"),
    Path("dataset/raw/disease/Potato___healthy")
]

output_folder = Path("dataset/processed/pest")

random.seed(42)

# Supported image formats
extensions = [".jpg", ".jpeg", ".png"]

# Get pest images
pest_images = [
    p for p in pest_source.rglob("*")
    if p.suffix.lower() in extensions
]

# Get healthy images
healthy_images = []

for folder in healthy_sources:
    if folder.exists():
        healthy_images.extend([
            p for p in folder.rglob("*")
            if p.suffix.lower() in extensions
        ])

if not pest_images:
    raise ValueError("No pest images found. Check the pest folder path.")

if not healthy_images:
    raise ValueError("No healthy images found. Check the disease folder paths.")

# Balance the two classes
sample_count = min(len(pest_images), len(healthy_images))

pest_images = random.sample(pest_images, sample_count)
healthy_images = random.sample(healthy_images, sample_count)

# Shuffle and split
random.shuffle(pest_images)
random.shuffle(healthy_images)

def split_images(images, class_name):

    total = len(images)

    train_end = int(total * 0.70)
    val_end = int(total * 0.85)

    splits = {
        "train": images[:train_end],
        "val": images[train_end:val_end],
        "test": images[val_end:]
    }

    for split_name, split_files in splits.items():

        destination = output_folder / split_name / class_name
        destination.mkdir(parents=True, exist_ok=True)

        for index, image_path in enumerate(split_files):
            new_name = f"{class_name}_{index}{image_path.suffix.lower()}"

            shutil.copy2(
                image_path,
                destination / new_name
            )

        print(
            f"{split_name} - {class_name}: {len(split_files)} images"
        )


# Prepare both classes
split_images(pest_images, "spider_mites")
split_images(healthy_images, "no_visible_pest")

print("\nPest dataset preparation completed!")
