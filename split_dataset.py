import splitfolders

input_folder = "dataset/raw/disease"


output_folder = "dataset/processed/disease"


splitfolders.ratio(
    input_folder,
    output=output_folder,
    seed=42,
    ratio=(0.70, 0.15, 0.15)
)

print("Dataset splitting completed!")
