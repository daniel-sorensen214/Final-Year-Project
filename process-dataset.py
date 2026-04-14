"""
Taking the desired amount of training, validation and testing samples 
from a full dataset
"""

import os
import random
import shutil

def get_files(path):
    return [f for f in os.listdir(path) if f.split(".")[1] in ["pfm","png","jpg","jpeg"]]

if __name__ == "__main__":

    DATASET_TYPE = "ship/ship" # coral, default, ship or industry
    INPUT_DIR = DATASET_TYPE

    DISPARITY_DIR = f"{INPUT_DIR}/disparity"
    LEFT_DIR = f"{INPUT_DIR}/images/left"
    RIGHT_DIR = f"{INPUT_DIR}/images/right"

    OUTPUT_TYPE = "original"
    OUTPUT_DIR = f"Datasets/{OUTPUT_TYPE}"

    splits = {"train":1000, "val":100, "test":100}
    types = ["disparity","left","right"]

    disparities = sorted(get_files(DISPARITY_DIR))
    left_images = sorted(get_files(LEFT_DIR))
    right_images = sorted(get_files(RIGHT_DIR))

    # Shuffle together
    combined = list(zip(disparities, left_images, right_images))
    random.seed(42)
    random.shuffle(combined)

    disparities, left_images, right_images = zip(*combined)

    # Create folders
    for split in splits:
        split_dir = os.path.join(OUTPUT_DIR, split)
        os.makedirs(split_dir, exist_ok=True)

        for t in types:
            os.makedirs(f"{split_dir}/{t}", exist_ok=True)

    # Train
    for i in range(splits["train"]):
        disp, left, right = disparities[i], left_images[i], right_images[i]

        shutil.copy2(f"{DISPARITY_DIR}/{disp}", f"{OUTPUT_DIR}/train/disparity/{disp}")
        shutil.copy2(f"{LEFT_DIR}/{left}", f"{OUTPUT_DIR}/train/left/{left}")
        shutil.copy2(f"{RIGHT_DIR}/{right}", f"{OUTPUT_DIR}/train/right/{right}")

    # Val
    start = splits["train"]
    end = start + splits["val"]

    for i in range(start, end):
        disp, left, right = disparities[i], left_images[i], right_images[i]

        shutil.copy2(f"{DISPARITY_DIR}/{disp}", f"{OUTPUT_DIR}/val/disparity/{disp}")
        shutil.copy2(f"{LEFT_DIR}/{left}", f"{OUTPUT_DIR}/val/left/{left}")
        shutil.copy2(f"{RIGHT_DIR}/{right}", f"{OUTPUT_DIR}/val/right/{right}")

    # Test
    start = splits["train"] + splits["val"]
    end = start + splits["test"]

    for i in range(start, end):
        disp, left, right = disparities[i], left_images[i], right_images[i]

        shutil.copy2(f"{DISPARITY_DIR}/{disp}", f"{OUTPUT_DIR}/test/disparity/{disp}")
        shutil.copy2(f"{LEFT_DIR}/{left}", f"{OUTPUT_DIR}/test/left/{left}")
        shutil.copy2(f"{RIGHT_DIR}/{right}", f"{OUTPUT_DIR}/test/right/{right}")
