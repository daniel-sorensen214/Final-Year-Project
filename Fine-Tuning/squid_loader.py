"""
SQUID Stereo Underwater Dataset Loader
Produces (left, right, disparity) tuples for each scene.

Dataset structure expected on disk

<root>/
  Katzaa/
    stereo_calibration_export.json
    image_set_01/
      LFT_4007resizedUndistort.tif
      RGT_4468resizedUndistort.tif
      distanceFromCamera.mat
      xyzPoints.mat
    image_set_02/ ...
  Michmoret/ ...
  Nachsolim/ ...
  Satil/ ...

Usage
-----
    python squid_loader.py --root /path/to/SQUID --output_dir ./outputs
    python squid_loader.py --root /path/to/SQUID --site Katzaa --visualize
    python squid_loader.py --root /path/to/SQUID --max_scenes 5
    python squid_loader.py --root /path/to/SQUID --export-structured
    python squid_loader.py --root /path/to/SQUID --export-structured --export-root ./squid

The script exposes a SQUIDDataset class you can import in your own code:

    from squid_loader import SQUIDDataset
    dataset = SQUIDDataset("/path/to/SQUID")
    for item in dataset:
        left   = item["left"]        # H×W×3 float32, [0,1]
        right  = item["right"]       # H×W×3 float32, [0,1]
        disp   = item["disparity"]   # H×W float32, pixels (NaN where invalid)
        meta   = item["meta"]        # dict with site, scene, baseline, focal_length…
"""

import argparse
import os
import sys
from pathlib import Path
from typing import Iterator, Optional

import json
import cv2
import numpy as np
from scipy.io import loadmat


def load_calibration(site_dir: Path) -> dict:
    """
    Returns a dict with keys: focal_length, baseline_m
    """
    calib_path = site_dir / "stereo_calibration_export.json"
    if not calib_path.exists():
        raise FileNotFoundError(f"Missing calibration export: {calib_path}")

    with open(calib_path, "r", encoding="utf-8") as f:
        calib = json.load(f)

    baseline_m = float(calib["baseline"])
    if baseline_m > 10.0:
        baseline_m /= 1000.0

    return dict(
        focal_length=float(calib["fx"]),
        baseline_m=baseline_m,
    )


def distance_to_disparity(distance_map: np.ndarray,
                           focal_length: float,
                           baseline_m: float,
                           distance_unit: str = "metres") -> np.ndarray:
    """
    disparity (px) = focal_length (px) × baseline (m) / distance (m)

    Invalid pixels (distance == 0 or NaN) are set to NaN in output.
    """
    dist = distance_map.astype(np.float32)

    if distance_unit == "centimetres":
        dist = dist / 100.0
    elif distance_unit == "millimetres":
        dist = dist / 1000.0

    valid = (dist > 0) & np.isfinite(dist)
    disp  = np.full_like(dist, np.nan)
    disp[valid] = (focal_length * baseline_m) / dist[valid]
    return disp


def _load_mat(path: Path) -> dict:
    data = loadmat(path, struct_as_record=False, squeeze_me=True)
    return {k: v for k, v in data.items() if not k.startswith("__")}


def load_distance_map(scene_dir: Path) -> np.ndarray:
    """
    Load SQUID left-view depth/distance.
    Prefers xyzPoints Z depth over radial distance maps.
    """
    xyz_path = scene_dir / "xyzPoints.mat"
    if xyz_path.exists():
        data = _load_mat(xyz_path)
        xyz = data.get("xyzPoints_l", data.get("xyzPoints"))
        if xyz is not None:
            xyz = np.asarray(xyz, dtype=np.float32)
            if xyz.ndim == 3:
                if xyz.shape[-1] == 3:
                    return np.abs(xyz[..., 2]).astype(np.float32)
                if xyz.shape[0] == 3:
                    return np.abs(np.moveaxis(xyz, 0, -1)[..., 2]).astype(np.float32)

    dist_path = scene_dir / "distanceFromCamera.mat"
    if dist_path.exists():
        data = _load_mat(dist_path)
        dist = data.get("dist_map_l")
        if dist is not None:
            return np.asarray(dist, dtype=np.float32)

    raise FileNotFoundError(f"No usable SQUID depth data found in {scene_dir}")


def load_tif(path: Path, normalise: bool = True) -> np.ndarray:
    """
    Load a TIF (potentially 16-bit) and return float32.
    If normalise=True and the image has ≥2 channels, output is in [0, 1].
    Single-channel images are returned with their metric values intact.
    """
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")

    img = img.astype(np.float32)

    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)   # H×W×3
        if normalise:
            max_val = 65535.0 if img.max() > 255 else 255.0
            img /= max_val
    return img


def _tifs_in(directory: Path) -> list[Path]:
    """Return all .tif / .tiff files directly inside a directory (not recursive)."""
    return sorted(
        p for p in directory.iterdir()
        if p.is_file() and p.suffix.lower() in (".tif", ".tiff")
    )


def _classify_tifs(tif_paths: list[Path]) -> dict:
  
    left_kw    = {"left", "lft", "leftimage"}
    right_kw   = {"right", "rgt", "rightimage"}
    dist_kw    = {"distance", "dist", "depth", "map", "distancemap", "depthmap"}

    assigned = {"left": None, "right": None, "distance": None}
    unmatched = []

    for p in tif_paths:
        stem = p.stem.lower()
        # strip common numeric suffixes so e.g. "img_left_01" still matches
        tokens = set(stem.replace("-", "_").split("_")) | {stem}
        if "resizedundistort" in stem and "lft" in stem:
            assigned["left"] = p
        elif "resizedundistort" in stem and "rgt" in stem:
            assigned["right"] = p
        elif tokens & dist_kw:
            assigned["distance"] = p
        elif tokens & left_kw:
            assigned["left"] = p
        elif tokens & right_kw:
            assigned["right"] = p
        else:
            unmatched.append(p)

    rgb_tifs = [p for p in tif_paths if p not in [assigned["distance"]]]
    if assigned["left"] is None and assigned["right"] is None:
        if len(rgb_tifs) == 2:
            assigned["left"]  = rgb_tifs[0]
            assigned["right"] = rgb_tifs[1]
            print(f"  [info] Auto-assigned (alphabetical): "
                  f"left={rgb_tifs[0].name}, right={rgb_tifs[1].name}")
        elif len(rgb_tifs) == 3 and assigned["distance"] is None:
            # 3 TIFs, none matched — take first two as left/right, third as distance
            assigned["left"]     = rgb_tifs[0]
            assigned["right"]    = rgb_tifs[1]
            assigned["distance"] = rgb_tifs[2]
            print(f"  [info] Auto-assigned 3-TIF heuristic: "
                  f"left={rgb_tifs[0].name}, right={rgb_tifs[1].name}, "
                  f"distance={rgb_tifs[2].name}")

    return assigned


def discover_scenes(root: Path, site_filter: Optional[str] = None,
                    verbose: bool = True) -> list[Path]:
    """
    Walk root and return sorted list of scene directories.

    A directory qualifies as a scene if it contains at least two TIF files
    (the stereo pair). No hardcoded filenames are assumed.
    """
    scenes = []
    for site_dir in sorted(root.iterdir()):
        if not site_dir.is_dir():
            continue
        if site_filter and site_dir.name.lower() != site_filter.lower():
            continue
        for scene_dir in sorted(site_dir.iterdir()):
            if not scene_dir.is_dir():
                continue
            tifs = _tifs_in(scene_dir)
            if len(tifs) >= 2:
                scenes.append(scene_dir)
                if verbose:
                    names = [p.name for p in tifs]
                    print(f"  [scan] {site_dir.name}/{scene_dir.name}: "
                          f"found TIFs → {names}")
    return scenes


class SQUIDDataset:
    """
    Iterable dataset over all SQUID stereo scenes.

    Parameters
    ----------
    root         : path to unpacked SQUID root (contains site folders)
    site         : restrict to one site, e.g. "Katzaa"
    normalise    : normalise RGB images to [0,1]            (default True)
    max_scenes   : cap number of scenes loaded (useful for quick tests)
    distance_unit: 'metres' | 'centimetres' | 'millimetres'
                   Set based on what unit your SQUID depth maps are stored in.
    """

    def __init__(self,
                 root: str | Path,
                 site: Optional[str] = None,
                 normalise: bool = True,
                 max_scenes: Optional[int] = None,
                  distance_unit: str = "metres"):
        self.root = Path(root)
        self.normalise = normalise
        self.distance_unit = distance_unit

        self._scenes = discover_scenes(self.root, site)
        if not self._scenes:
            raise FileNotFoundError(
                f"No SQUID scenes found under {self.root}. "
                "Check the root path and that at least one site folder is present."
            )
        if max_scenes:
            self._scenes = self._scenes[:max_scenes]

        print(f"[SQUID] Found {len(self._scenes)} scene(s) "
              f"(site filter: {site or 'all'})")

    def __len__(self) -> int:
        return len(self._scenes)

    def __getitem__(self, idx: int) -> dict:
        return self._load_scene(self._scenes[idx])

    def __iter__(self) -> Iterator[dict]:
        for scene_dir in self._scenes:
            yield self._load_scene(scene_dir)


    def _load_scene(self, scene_dir: Path) -> dict:
        site_name = scene_dir.parent.name
        scene_id  = scene_dir.name

      
        tifs = _tifs_in(scene_dir)
        assigned = _classify_tifs(tifs)
 
        left_path  = assigned["left"]
        right_path = assigned["right"]

        if left_path is None or right_path is None:
            raise FileNotFoundError(
                f"Could not identify left/right TIF pair in: {scene_dir}\n"
                f"  Files found: {[p.name for p in tifs]}\n"
                f"  Hint: rename your images to contain 'left'/'right' "
                f"(or 'L'/'R') in the filename."
            )

        left  = load_tif(left_path,  normalise=self.normalise)
        right = load_tif(right_path, normalise=self.normalise)

        distance_map = load_distance_map(scene_dir)

        calib = load_calibration(scene_dir.parent)

    
        disparity = distance_to_disparity(
            distance_map,
            focal_length=calib["focal_length"],
            baseline_m=calib["baseline_m"],
            distance_unit=self.distance_unit,
        )

        meta = dict(
            site=site_name,
            scene=scene_id,
            scene_dir=str(scene_dir),
            has_calibration=True,
            focal_length=calib["focal_length"],
            baseline_m=calib["baseline_m"],
        )

        return dict(left=left, right=right, disparity=disparity, meta=meta)



def visualize_item(item: dict, save_path: Optional[Path] = None):
    """Show (or save) left / right / disparity as a side-by-side panel."""
    import matplotlib.pyplot as plt
    import matplotlib.colors as mcolors

    left  = item["left"]
    right = item["right"]
    disp  = item["disparity"]
    meta  = item["meta"]

    ncols = 3 if disp is not None else 2
    fig, axes = plt.subplots(1, ncols, figsize=(7 * ncols, 6))
    fig.suptitle(f"{meta['site']} / scene {meta['scene']}  |  "
                 f"f={meta['focal_length']:.1f}px  "
                 f"b={meta['baseline_m']:.4f}m"
                 if meta["focal_length"] else
                 f"{meta['site']} / scene {meta['scene']}", fontsize=13)

    axes[0].imshow(np.clip(left,  0, 1)); axes[0].set_title("Left");  axes[0].axis("off")
    axes[1].imshow(np.clip(right, 0, 1)); axes[1].set_title("Right"); axes[1].axis("off")

    if disp is not None:
        valid = disp[np.isfinite(disp)]
        vmin, vmax = (np.percentile(valid, 2), np.percentile(valid, 98)) if valid.size else (0, 1)
        im = axes[2].imshow(disp, cmap="plasma", vmin=vmin, vmax=vmax)
        axes[2].set_title("Disparity (px)"); axes[2].axis("off")
        fig.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04, label="px")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=120, bbox_inches="tight")
        print(f"  Saved → {save_path}")
    else:
        plt.show()
    plt.close()


def export_structured_item(item: dict, export_root: Path):
    """
    Save one processed SQUID scene into:
      <export_root>/<site>/left/
      <export_root>/<site>/right/
      <export_root>/<site>/disparity/
    """
    meta = item["meta"]
    site_dir = export_root / meta["site"]
    left_dir = site_dir / "left"
    right_dir = site_dir / "right"
    disp_dir = site_dir / "disparity"

    left_dir.mkdir(parents=True, exist_ok=True)
    right_dir.mkdir(parents=True, exist_ok=True)
    disp_dir.mkdir(parents=True, exist_ok=True)

    stem = f"{meta['site']}_{meta['scene']}"

    left = np.clip(item["left"], 0.0, 1.0)
    right = np.clip(item["right"], 0.0, 1.0)

    left_u8 = (left * 255.0).round().astype(np.uint8)
    right_u8 = (right * 255.0).round().astype(np.uint8)

    cv2.imwrite(str(left_dir / f"{stem}.png"), cv2.cvtColor(left_u8, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(right_dir / f"{stem}.png"), cv2.cvtColor(right_u8, cv2.COLOR_RGB2BGR))
    np.save(disp_dir / f"{stem}.npy", item["disparity"].astype(np.float32))


def main():
    parser = argparse.ArgumentParser(
        description="Load SQUID stereo dataset and export (left, right, disparity).")
    parser.add_argument("--root",        required=True,
                        help="Path to SQUID dataset root directory")
    parser.add_argument("--site",        default=None,
                        help="Restrict to one site (Katzaa|Michmoret|Nachsholim|Satil)")
    parser.add_argument("--output_dir",  default=None,
                        help="If set, save visualisations + numpy arrays here")
    parser.add_argument("--max_scenes",  type=int, default=None,
                        help="Load only the first N scenes")
    parser.add_argument("--visualize",   action="store_true",
                        help="Display each scene interactively")
    parser.add_argument("--save_npy",    action="store_true",
                        help="Save left/right/disparity as .npy files")
    parser.add_argument("--export-structured", action="store_true",
                        help="Export each site to left/right/disparity folders under --export-root")
    parser.add_argument("--export-root", default=None,
                        help="Root directory for --export-structured (defaults to --root)")
    parser.add_argument("--distance_unit", default="metres",
                        choices=["metres", "centimetres", "millimetres"])
    args = parser.parse_args()

    dataset = SQUIDDataset(
        root=args.root,
        site=args.site,
        max_scenes=args.max_scenes,
        distance_unit=args.distance_unit,
    )

    output_dir = Path(args.output_dir) if args.output_dir else None
    if output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)

    export_root = Path(args.export_root) if args.export_root else Path("squid")
    if args.export_structured:
        export_root.mkdir(parents=True, exist_ok=True)

    for i, item in enumerate(dataset):
        meta = item["meta"]
        tag  = f"{meta['site']}_{meta['scene']}"

        print(f"[{i+1:03d}/{len(dataset)}] {tag}  "
              f"left={item['left'].shape}  "
              f"disp={'present' if item['disparity'] is not None else 'missing'}")

        if args.visualize or (output_dir and not args.save_npy):
            save_path = (output_dir / f"{tag}_viz.png") if output_dir else None
            visualize_item(item, save_path=save_path)

        if args.save_npy and output_dir:
            np.save(output_dir / f"{tag}_left.npy",      item["left"])
            np.save(output_dir / f"{tag}_right.npy",     item["right"])
            if item["disparity"] is not None:
                np.save(output_dir / f"{tag}_disparity.npy", item["disparity"])

        if args.export_structured:
            export_structured_item(item, export_root)
            print(f"  Exported structured sample → {export_root / meta['site']}")

    print(f"\nDone. Processed {len(dataset)} scenes.")


if __name__ == "__main__":
    main()
