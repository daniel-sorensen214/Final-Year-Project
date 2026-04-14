import os
import torch

import numpy as np
from PIL import Image
from tqdm import tqdm
from transformers import AutoImageProcessor, AutoModelForDepthEstimation
  

# Process depths
def process_folder(side):
    input_dir = os.path.join(INPUT_ROOT, side)
    output_dir = os.path.join(OUTPUT_ROOT, side)

    image_files = sorted(os.listdir(input_dir))

    for filename in tqdm(image_files, desc=f"Processing {side}"):
        input_path = os.path.join(input_dir, filename)
        output_path = os.path.join(output_dir, filename)
        
        # Load image
        image = Image.open(input_path).convert("RGB")

        # Prepare input
        inputs = processor(images=image, return_tensors="pt").to(DEVICE)

        # Forward pass
        with torch.no_grad():
            outputs = model(**inputs)
            predicted_depth = outputs.predicted_depth

        # Resize to original size
        prediction = torch.nn.functional.interpolate(
            predicted_depth.unsqueeze(1),
            size=image.size[::-1],  # (H, W)
            mode="bicubic",
            align_corners=False,
        ).squeeze()

        depth = prediction.cpu().numpy()

        # Normalize depth for visualization
        depth_min = depth.min()
        depth_max = depth.max()
        depth = (depth - depth_min) / (depth_max - depth_min + 1e-8)
        depth = (depth * 255).astype(np.uint8)

        depth_image = Image.fromarray(depth)
        depth_image.save(output_path)


# Run process
if __name__ == "__main__":
    # Configure
    style_type = "1to1" # 1to1 or all
    model_name = "LiheYoung/depth-anything-base-hf"

    BASE_FOLDER = f"inputs/{style_type}/content"
    INPUT_ROOT = f"{BASE_FOLDER}/images"
    OUTPUT_ROOT = f"{BASE_FOLDER}/depths"
    MODEL_NAME = model_name  
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    # Load model 
    print("Loading model...")
    processor = AutoImageProcessor.from_pretrained(MODEL_NAME)
    model = AutoModelForDepthEstimation.from_pretrained(MODEL_NAME)
    model.to(DEVICE)
    model.eval()

    # Process each side in stereo pair
    process_folder("left")
    process_folder("right")
    print("Done.")
