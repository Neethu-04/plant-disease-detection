import os
import shutil
import random

# Define dataset paths
DATASET_PATH = "data"
TRAIN_PATH = "train"
VAL_PATH = "validation"
TEST_PATH = "test"
SPLIT_RATIO = 0.8  # 80% Train, 10% Validation, 10% Test

# Ensure all directories exist
for folder in [TRAIN_PATH, VAL_PATH, TEST_PATH]:
    os.makedirs(folder, exist_ok=True)

# Split the dataset
for category in os.listdir(DATASET_PATH):
    category_path = os.path.join(DATASET_PATH, category)
    if os.path.isdir(category_path):
        images = os.listdir(category_path)
        random.shuffle(images)

        train_split = int(len(images) * SPLIT_RATIO)
        val_split = int(len(images) * (SPLIT_RATIO + 0.1))

        # Create category directories in train, validation, and test folders
        for folder in [TRAIN_PATH, VAL_PATH, TEST_PATH]:
            os.makedirs(os.path.join(folder, category), exist_ok=True)

        # Move images to respective folders
        for img in images[:train_split]:
            shutil.copy(os.path.join(category_path, img), os.path.join(TRAIN_PATH, category, img))
        
        for img in images[train_split:val_split]:
            shutil.copy(os.path.join(category_path, img), os.path.join(VAL_PATH, category, img))

        for img in images[val_split:]:
            shutil.copy(os.path.join(category_path, img), os.path.join(TEST_PATH, category, img))

print("✅ Dataset split completed successfully!")
