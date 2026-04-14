""" 
A test to see if the stylised stereo pairs have remained stereo coherent 
"""

import sys
import os

import torch 
import cv2
import numpy as np
import torchvision.transforms as transforms
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))) # Find packages outside current dir
from collections import OrderedDict
# from stereo_pipeline import StereoAdapter

STYLE_DIR = "outputs_1to1"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

stereo = cv2.StereoSGBM_create(
    minDisparity=0,
    numDisparities=128,
    blockSize=5,
    P1=8 * 1 * (5 ** 2),
    P2=32 * 1 * (5 ** 2),
    disp12MaxDiff=1,
    uniquenessRatio=10,
    speckleWindowSize=50,
    speckleRange=2,
    preFilterCap=31,
    mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
)
stereo_r = cv2.ximgproc.createRightMatcher(stereo) if hasattr(cv2, "ximgproc") else None

# Transform image to tensor
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485,0.456,0.406],
        std=[0.229,0.224,0.225]
    )
])

def load_image(path):
    image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    # image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # image = transform(image).unsqueeze(0).to(DEVICE)

    return image

# Run inference
def get_disparity(model, left, right):
    with torch.no_grad():
        disp = model(left, right)

    return disp

def disparity_preview(disp):
    if isinstance(disp, torch.Tensor):
        disp = disp.detach().cpu().numpy()

    disp = np.asarray(disp, dtype=np.float32).squeeze()
    if disp.ndim != 2:
        raise ValueError(f"Expected 2D disparity for preview, got {disp.shape}")

    valid = np.isfinite(disp) & (disp > 0)
    vis = np.zeros_like(disp, dtype=np.uint8)

    if np.any(valid):
        lo = float(np.percentile(disp[valid], 1))
        hi = float(np.percentile(disp[valid], 99))
        if hi <= lo:
            hi = lo + 1.0
        scaled = np.clip((disp - lo) * 255.0 / (hi - lo), 0, 255)
        vis = scaled.astype(np.uint8)
        vis[~valid] = 0

    disp_color = cv2.applyColorMap(vis, cv2.COLORMAP_TURBO)
    valid_mask = (valid.astype(np.uint8) * 255)
    valid_mask = cv2.cvtColor(valid_mask, cv2.COLOR_GRAY2BGR)

    return np.hstack([disp_color, valid_mask])


# Show the visible depth-map
def show_disparity(disp, window_name="Disparity"):
    preview = disparity_preview(disp)
    cv2.imshow(window_name, preview)
    cv2.waitKey(0)

# Save the depth-map to a specified path
def save_disparity_image(disp, path):
    """
    disp: disparity tensor (B,H,W) or (B,1,H,W)
    path: full output file path 
    """

    os.makedirs(os.path.dirname(path), exist_ok=True)

    preview = disparity_preview(disp)
    cv2.imwrite(path, preview)

def lr_disparity_consistency(disp_L, disp_R):
    """
    disp_L: disparity left->right, shape (H,W), (B,H,W), or (B,1,H,W)
    disp_R: disparity right->left, shape (H,W), (B,H,W), or (B,1,H,W)
    """

    if isinstance(disp_L, torch.Tensor):
        disp_L = disp_L.detach().cpu().numpy()
    if isinstance(disp_R, torch.Tensor):
        disp_R = disp_R.detach().cpu().numpy()

    disp_L = np.asarray(disp_L, dtype=np.float32).squeeze()
    disp_R = np.asarray(disp_R, dtype=np.float32).squeeze()

    if disp_L.ndim != 2 or disp_R.ndim != 2:
        raise ValueError(f"Expected 2D disparities after squeeze, got {disp_L.shape} and {disp_R.shape}")
    if disp_L.shape != disp_R.shape:
        raise ValueError(f"Shape mismatch: disp_L {disp_L.shape}, disp_R {disp_R.shape}")


    disp_L[disp_L <= 0] = np.nan

    disp_R_finite = disp_R[np.isfinite(disp_R)]
    if disp_R_finite.size:
        if np.nanmedian(disp_R_finite) < 0:
            disp_R = -disp_R
    disp_R[disp_R <= 0] = np.nan

    h, w = disp_L.shape
    xs, ys = np.meshgrid(np.arange(w), np.arange(h))
    xr = np.rint(xs - np.nan_to_num(disp_L, nan=-1e9)).astype(np.int32)

    valid = np.isfinite(disp_L) & (xr >= 0) & (xr < w)
    if not np.any(valid):
        return {
            "valid_ratio": 0.0,
            "mean_error": float("inf"),
            "median_error": float("inf"),
            "pct_lt_1px": 0.0,
            "pct_lt_2px": 0.0,
        }

    yv = ys[valid]
    xv = xs[valid]
    xrv = xr[valid]
    disp_r_samples = disp_R[yv, xrv]
    valid2 = np.isfinite(disp_r_samples)

    if not np.any(valid2):
        return {
            "valid_ratio": 0.0,
            "mean_error": float("inf"),
            "median_error": float("inf"),
            "pct_lt_1px": 0.0,
            "pct_lt_2px": 0.0,
        }

    final_mask = np.zeros_like(valid, dtype=bool)
    final_mask[yv[valid2], xv[valid2]] = True
    errors = np.abs(disp_L[final_mask] - disp_r_samples[valid2])

    return {
        "valid_ratio": float(np.mean(final_mask)),
        "mean_error": float(np.mean(errors)),
        "median_error": float(np.median(errors)),
        "pct_lt_1px": float(np.mean(errors < 1.0)),
        "pct_lt_2px": float(np.mean(errors < 2.0)),
    }


if __name__ == "__main__":
    record = []

    left_files = sorted([f for f in os.listdir(f"{STYLE_DIR}/left") if f.endswith(('.jpg', '.png', '.jpeg', '.bmp', '.tiff'))])
    right_files = sorted([f for f in os.listdir(f"{STYLE_DIR}/right") if f.endswith(('.jpg', '.png', '.jpeg', '.bmp', '.tiff'))])

    for left_file, right_file in zip(left_files, right_files):
        left = load_image(f"{STYLE_DIR}/left/{left_file}")
        right = load_image(f"{STYLE_DIR}/right/{right_file}")

        # disp_l = get_disparity(model, left, right)
        # disp_r = get_disparity(model, right, left)
        disp_l = stereo.compute(left, right).astype(np.float32) / 16.0
        if stereo_r is not None:
            disp_r = stereo_r.compute(right, left).astype(np.float32) / 16.0
        else:
            disp_r = stereo.compute(right, left).astype(np.float32) / 16.0
        cv2.imshow("disparity", disparity_preview(disp_l))
        cv2.waitKey(300)

     

        lr_consistency = lr_disparity_consistency(disp_l, disp_r)

        record.append((left_file, right_file, lr_consistency))
    
    for r in record:
        print(
            f"Stereo Pair: {r[0].split('.')[0]} | "
            f"Mean LR Error: {r[2]['mean_error']:.3f}px | "
            f"Median: {r[2]['median_error']:.3f}px | "
            f"Valid: {r[2]['valid_ratio']:.3f} | "
            f"<1px: {r[2]['pct_lt_1px']:.3f} | "
            f"<2px: {r[2]['pct_lt_2px']:.3f}\n"
        )
