"""
Dataset loader for stereo disparity fine-tuning and evaluation.

Expected layouts:
    Datasets/<dataset_name>/<split>/left|right|disparity/
or
    <dataset_dir>/left|right|disparity/
"""

from pathlib import Path
import json

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from scipy.io import loadmat


LEFT_DIR_NAMES = ("left", "image_left", "im0", "left_images")
RIGHT_DIR_NAMES = ("right", "image_right", "im1", "right_images")
DISP_DIR_NAMES = ("disparity", "disp", "disparities", "ground_truth", "gt")


def _mat_to_builtin(obj):
    if isinstance(obj, np.ndarray):
        if obj.dtype == object:
            if obj.size == 1:
                return _mat_to_builtin(obj.item())
            return [_mat_to_builtin(x) for x in obj.flat]
        return obj

    if hasattr(obj, "_fieldnames"):
        return {name: _mat_to_builtin(getattr(obj, name)) for name in obj._fieldnames}

    return obj


def _load_mat_file(path: Path) -> dict:
    data = loadmat(path, struct_as_record=False, squeeze_me=True)
    return {
        key: _mat_to_builtin(value)
        for key, value in data.items()
        if not key.startswith("__")
    }


def _find_array(value, predicate):
    if isinstance(value, dict):
        for item in value.values():
            result = _find_array(item, predicate)
            if result is not None:
                return result
        return None

    if isinstance(value, list):
        for item in value:
            result = _find_array(item, predicate)
            if result is not None:
                return result
        return None

    if isinstance(value, np.ndarray) and predicate(value):
        return value

    return None


def _find_first_numeric_array(value, min_size: int = 1):
    if isinstance(value, dict):
        for item in value.values():
            result = _find_first_numeric_array(item, min_size=min_size)
            if result is not None:
                return result
        return None

    if isinstance(value, list):
        for item in value:
            result = _find_first_numeric_array(item, min_size=min_size)
            if result is not None:
                return result
        return None

    if isinstance(value, np.ndarray) and np.issubdtype(value.dtype, np.number) and value.size >= min_size:
        return value

    return None


def _get_nested(mapping, *keys):
    current = mapping
    for key in keys:
        if not isinstance(current, dict) or key not in current:
            return None
        current = current[key]
    return current


def _extract_stereo_baseline_and_focal(stereo_params_path: Path) -> tuple[float, float]:
    export_json_path = stereo_params_path.with_name("stereo_calibration_export.json")
    if export_json_path.exists():
        with open(export_json_path, "r", encoding="utf-8") as f:
            calib = json.load(f)
        baseline = float(calib["baseline"])
      
        if baseline > 10.0:
            baseline = baseline / 1000.0
        return baseline, float(calib["fx"])

    stereo_params = _load_mat_file(stereo_params_path)
    stereo_obj = stereo_params.get("stereoParams")
    if stereo_obj is None:
        stereo_obj = next(iter(stereo_params.values()))

    translation = _get_nested(stereo_obj, "TranslationOfCamera2")
    if translation is None:
        translation = _get_nested(stereo_obj, "PoseCamera2", "Translation")
    if translation is None:
        baseline_value = _get_nested(stereo_obj, "Baseline")
        if baseline_value is None:
            baseline_value = _get_nested(stereo_obj, "baseline")
        if baseline_value is None:
            baseline_value = _get_nested(stereo_obj, "BaseLine")
        if baseline_value is not None:
            baseline = float(np.asarray(baseline_value, dtype=np.float32).reshape(-1)[0])
        else:
            raise KeyError(f"Could not find stereo translation in {stereo_params_path}")
    if translation is not None:
        baseline = float(np.linalg.norm(np.asarray(translation, dtype=np.float32).reshape(-1)))

    focal = _get_nested(stereo_obj, "CameraParameters1", "FocalLength")
    if focal is None:
        focal = _get_nested(stereo_obj, "CameraParameters1", "Intrinsics", "FocalLength")
    if focal is None:
        intrinsic_matrix = _get_nested(stereo_obj, "CameraParameters1", "IntrinsicMatrix")
        if intrinsic_matrix is not None:
            intrinsic_matrix = np.asarray(intrinsic_matrix, dtype=np.float32)
            focal = np.array([intrinsic_matrix[0, 0], intrinsic_matrix[1, 1]], dtype=np.float32)

    if focal is None:
        raise KeyError(f"Could not find focal length in {stereo_params_path}")

    focal = np.asarray(focal, dtype=np.float32).reshape(-1)
    return baseline, float(focal[0])


def _extract_squid_depth_map(image_set_dir: Path) -> np.ndarray:
    xyz_path = image_set_dir / "xyzPoints.mat"
    if xyz_path.exists():
        xyz_data = _load_mat_file(xyz_path)
        xyz = xyz_data.get("xyzPoints_l")
        if xyz is None:
            xyz = xyz_data.get("xyzPoints")
        if xyz is None:
            xyz = _find_array(xyz_data, lambda arr: arr.ndim == 3 and 3 in arr.shape)
        if xyz is not None:
            xyz = np.asarray(xyz, dtype=np.float32)
            if xyz.shape[-1] != 3:
                xyz = np.moveaxis(xyz, 0, -1)
            depth = xyz[..., 2]
            return np.abs(depth).astype(np.float32)

    distance_path = image_set_dir / "distanceFromCamera.mat"
    if distance_path.exists():
        distance_data = _load_mat_file(distance_path)
        distance = distance_data.get("dist_map_l")
        if distance is not None:
            return np.asarray(distance, dtype=np.float32)

    raise FileNotFoundError(f"Could not find SQUID depth data in {image_set_dir}")


def _load_squid_disparity(image_set_dir: Path, stereo_params_path: Path) -> np.ndarray:
    depth = _extract_squid_depth_map(image_set_dir)
    baseline, fx = _extract_stereo_baseline_and_focal(stereo_params_path)

    disparity = np.zeros_like(depth, dtype=np.float32)
    valid = np.isfinite(depth) & (depth > 1e-6)
    disparity[valid] = (fx * baseline) / depth[valid]
    return disparity


def load_disparity(path: str) -> np.ndarray:
    """
    Load a disparity map. Supports:
      - .npy   (float32 array)
      - .png   (16-bit PNG, divide by 256 convention used by KITTI)
      - .pfm   (portable float map)
    """
    path = Path(path)
    ext = path.suffix.lower()

    if ext == ".npy":
        return np.load(str(path)).astype(np.float32)

    elif ext == ".pfm":
        return _read_pfm(str(path))

    elif ext in (".png", ".tiff", ".tif"):
        img = np.array(Image.open(str(path)), dtype=np.float32)
        if img.ndim == 2:
            # 16-bit KITTI-style: divide by 256
            return img / 256.0
        else:
            # Some datasets store disparity as RGB where R channel = disparity
            return img[..., 0] / 256.0

    else:
        raise ValueError(f"Unsupported disparity format: {ext}")


def _read_pfm(path: str) -> np.ndarray:
    with open(path, "rb") as f:
        header = f.readline().decode("utf-8").strip()
        if header not in ("PF", "Pf"):
            raise ValueError("Not a PFM file.")
        dims = f.readline().decode("utf-8").strip().split()
        w, h = int(dims[0]), int(dims[1])
        scale = float(f.readline().decode("utf-8").strip())
        endian = "<" if scale < 0 else ">"
        data = np.frombuffer(f.read(), dtype=np.dtype(endian + "f"))
        data = data.reshape((h, w, -1)).squeeze()
        return np.flipud(data).astype(np.float32)



class StereoDataset(Dataset):
    """
    Loads left image, right image, and disparity map triplets.

    Args:
        root:         Path to Datasets/ folder.
        dataset_name: "original" or "augmented".
        split:        "train", "val", or "test".
        img_size:     Optional (H, W) to resize inputs. None = keep original.
    """

    def __init__(self, root: str, dataset_name: str | None, split: str | None, img_size=None):
        self.root = Path(root)
        self.split_dir = _resolve_dataset_dir(self.root, dataset_name, split)
        self.img_size = img_size  # (H, W) or None

        self.left_dir = _find_first_existing_dir(self.split_dir, LEFT_DIR_NAMES)
        self.right_dir = _find_first_existing_dir(self.split_dir, RIGHT_DIR_NAMES)
        self.disp_dir = _find_first_existing_dir(self.split_dir, DISP_DIR_NAMES)

        assert self.left_dir is not None, f"Missing left-image directory in {self.split_dir}"
        assert self.right_dir is not None, f"Missing right-image directory in {self.split_dir}"
        assert self.disp_dir is not None, f"Missing disparity directory in {self.split_dir}"

        # Match left images to their right + disparity counterparts by stem
        self.samples = self._build_sample_list()
        assert len(self.samples) > 0, f"No samples found in {self.split_dir}"

    def _build_sample_list(self):
        img_exts = {".png", ".jpg", ".jpeg"}
        disp_exts = {".npy", ".pfm", ".png", ".tiff", ".tif"}

        left_files = sorted([
            f for f in self.left_dir.iterdir()
            if f.suffix.lower() in img_exts
        ])

        samples = []
        for lf in left_files:
            stem = lf.stem

           
            rf = next((self.right_dir / (stem + ext) for ext in img_exts
                       if (self.right_dir / (stem + ext)).exists()), None)
            df = next((self.disp_dir / (stem + ext) for ext in disp_exts
                       if (self.disp_dir / (stem + ext)).exists()), None)

            # Fallback for the augmented stylized dataset naming pattern.
            if rf is None or df is None:
                style = "_stylized" + stem.split("stylized")[1] if "stylized" in stem else ""
                base_stem = stem.split("_")[0] if "_" in stem else stem

                if rf is None:
                    rf = next((self.right_dir / (base_stem + style + ext) for ext in img_exts
                               if (self.right_dir / (base_stem + style + ext)).exists()), None)
                if df is None:
                    df = next((self.disp_dir / (base_stem + ext) for ext in disp_exts
                               if (self.disp_dir / (base_stem + ext)).exists()), None)
            
            if rf is not None and df is not None:
                samples.append((lf, rf, df))
            else:
                print(f"[WARN] Skipping {stem}: missing right={rf is None}, disp={df is None}")

        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        left_path, right_path, disp_path = self.samples[idx]

        left  = Image.open(str(left_path)).convert("RGB")
        right = Image.open(str(right_path)).convert("RGB")
        orig_w, orig_h = left.size

        if self.img_size is not None:
            h, w = self.img_size
            left  = left.resize((w, h), Image.BILINEAR)
            right = right.resize((w, h), Image.BILINEAR)

        disp = load_disparity(str(disp_path))  # H x W float32

        if self.img_size is not None:
            h, w = self.img_size
            disp = np.array(Image.fromarray(disp).resize((w, h), Image.NEAREST))
            # Disparity is measured in horizontal pixels, so it must be scaled
            # when the image width changes.
            disp = disp * (w / orig_w)

       
        left_t = torch.from_numpy(np.array(left, dtype=np.float32)).permute(2, 0, 1).contiguous()
        right_t = torch.from_numpy(np.array(right, dtype=np.float32)).permute(2, 0, 1).contiguous()
        disp_t  = torch.from_numpy(disp).unsqueeze(0)  # 1 x H x W

        return {
            "left":  left_t,
            "right": right_t,
            "disp":  disp_t,
            "left_path": str(left_path),
        }


class SquidStereoDataset(Dataset):
    """
    Loader for the official SQUID dataset site layout.

    Expected structure:
        <site_root>/
            stereoParams0.5.mat
            image_set_01/
                LFT_*resizedUndistort.tif
                RGT_*resizedUndistort.tif
                xyzPoints.mat
                distanceFromCamera.mat
    """

    def __init__(self, root: str, img_size=None):
        self.root = Path(root)
        self.img_size = img_size
        self.stereo_params_path = self.root / "stereoParams0.5.mat"

        assert self.stereo_params_path.exists(), f"Missing: {self.stereo_params_path}"
        self.samples = self._build_sample_list()
        assert len(self.samples) > 0, f"No SQUID samples found in {self.root}"

    def _build_sample_list(self):
        samples = []
        image_set_dirs = sorted([
            p for p in self.root.iterdir()
            if p.is_dir() and p.name.startswith("image_set_")
        ])

        for image_set_dir in image_set_dirs:
            left_path = next(iter(sorted(image_set_dir.glob("LFT_*resizedUndistort.tif"))), None)
            right_path = next(iter(sorted(image_set_dir.glob("RGT_*resizedUndistort.tif"))), None)

            if left_path is None or right_path is None:
                left_path = next(iter(sorted(image_set_dir.glob("LFT_*.tif"))), None)
                right_path = next(iter(sorted(image_set_dir.glob("RGT_*.tif"))), None)

            if left_path is None or right_path is None:
                print(f"[WARN] Skipping {image_set_dir}: missing SQUID stereo pair")
                continue

            samples.append((left_path, right_path, image_set_dir))

        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        left_path, right_path, image_set_dir = self.samples[idx]

        left = Image.open(str(left_path)).convert("RGB")
        right = Image.open(str(right_path)).convert("RGB")
        orig_w, _ = left.size

        if self.img_size is not None:
            h, w = self.img_size
            left = left.resize((w, h), Image.BILINEAR)
            right = right.resize((w, h), Image.BILINEAR)

        disp = _load_squid_disparity(image_set_dir, self.stereo_params_path)

        if self.img_size is not None:
            h, w = self.img_size
            disp = np.array(Image.fromarray(disp).resize((w, h), Image.NEAREST))
            disp = disp * (w / orig_w)

        left_t = torch.from_numpy(np.array(left, dtype=np.float32)).permute(2, 0, 1).contiguous()
        right_t = torch.from_numpy(np.array(right, dtype=np.float32)).permute(2, 0, 1).contiguous()
        disp_t = torch.from_numpy(disp.astype(np.float32)).unsqueeze(0)

        return {
            "left": left_t,
            "right": right_t,
            "disp": disp_t,
            "left_path": str(left_path),
        }


def _find_first_existing_dir(base_dir: Path, candidates: tuple[str, ...]) -> Path | None:
    for name in candidates:
        candidate = base_dir / name
        if candidate.exists():
            return candidate
    return None


def _resolve_dataset_dir(root: Path, dataset_name: str | None, split: str | None) -> Path:
    if dataset_name:
        dataset_root = root / dataset_name
    else:
        dataset_root = root

    if split and (dataset_root / split).exists():
        return dataset_root / split
    return dataset_root


def is_squid_dataset_dir(path: Path) -> bool:
    return path.exists() and (path / "stereoParams0.5.mat").exists() and any(
        child.is_dir() and child.name.startswith("image_set_")
        for child in path.iterdir()
    )


def build_dataloaders(cfg: dict) -> dict:
    """
    Build train/val dataloaders from config dict.

    Config keys used:
        dataset_root, dataset_name, img_size,
        batch_size, num_workers
    """
    img_size = tuple(cfg.get("img_size")) if cfg.get("img_size") else None

    loaders = {}
    pin_memory = torch.cuda.is_available()
    num_workers = cfg.get("num_workers", 4)
    for split in ("train", "val"):
        ds = StereoDataset(
            root=cfg["dataset_root"],
            dataset_name=cfg["dataset_name"],
            split=split,
            img_size=img_size,
        )
        shuffle = (split == "train")
        loaders[split] = DataLoader(
            ds,
            batch_size=cfg["batch_size"],
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=(num_workers > 0),
            drop_last=(split == "train"),
        )
        print(f"[Dataset] {cfg['dataset_name']}/{split}: {len(ds)} samples")

    return loaders


def build_dataloader_for_split(cfg: dict, split: str, shuffle: bool = False) -> DataLoader:
    """
    Build a dataloader for a single split ("train", "val", or "test").
    """
    img_size = tuple(cfg.get("img_size")) if cfg.get("img_size") else None
    dataset_root = Path(cfg.get("dataset_dir", cfg["dataset_root"]))
    dataset_name = cfg.get("dataset_name")
    resolved_dir = _resolve_dataset_dir(dataset_root, dataset_name, split)

    if is_squid_dataset_dir(resolved_dir):
        ds = SquidStereoDataset(root=str(resolved_dir), img_size=img_size)
    else:
        ds = StereoDataset(
            root=str(dataset_root),
            dataset_name=dataset_name,
            split=split,
            img_size=img_size,
        )
    pin_memory = torch.cuda.is_available()
    num_workers = cfg.get("num_workers", 4)

    loader = DataLoader(
        ds,
        batch_size=cfg["batch_size"],
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=(num_workers > 0),
        drop_last=False,
    )
    dataset_label = cfg.get("dataset_name") or resolved_dir.name
    print(f"[Dataset] {dataset_label}/{split}: {len(ds)} samples")
    return loader
