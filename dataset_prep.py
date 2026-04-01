"""
Dataset Preparation for Indian Traffic Sign Detection
Supports: Roboflow auto-download OR manual zip extraction
"""

import zipfile
import shutil
import yaml
from pathlib import Path


# Known working Indian Traffic Sign datasets on Roboflow Universe
# Script tries each one until one works
ROBOFLOW_DATASETS = [
    ("indian-traffic-signs-ixjzf", "thinkautonomous",        1),
    ("indian-traffic-sign",        "indian-traffic-sign-detection", 1),
    ("traffic-signs-india",        "roboflow-universe-projects", 1),
    ("indian-traffic-sign-mnvfj",  "roboflow-universe-projects", 3),
    ("indian-traffic-sign-mnvfj",  "roboflow-universe-projects", 2),
    ("indian-traffic-sign-mnvfj",  "roboflow-universe-projects", 1),
]


def try_roboflow_download(api_key: str) -> bool:
    """Try multiple dataset slugs until one works."""
    from roboflow import Roboflow
    rf = Roboflow(api_key=api_key)

    for project_slug, workspace_slug, version in ROBOFLOW_DATASETS:
        try:
            print(f"  Trying: {workspace_slug}/{project_slug} v{version} ...")
            project = rf.workspace(workspace_slug).project(project_slug)
            dataset = project.version(version).download("yolov8", location="./dataset")
            print(f"[✓] Downloaded: {workspace_slug}/{project_slug} v{version}")
            return True
        except Exception as e:
            print(f"  [✗] Failed: {e}")
            continue

    return False


def extract_manual_zip():
    """Extract a manually downloaded Roboflow zip into ./dataset/"""
    zips = list(Path(".").glob("*.zip"))
    if not zips:
        return False

    zip_path = zips[0]
    print(f"[✓] Found zip: {zip_path.name}")

    extract_dir = Path("dataset_raw")
    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(extract_dir)

    # Find the extracted folder (Roboflow zips have a subfolder)
    subdirs = [d for d in extract_dir.iterdir() if d.is_dir()]
    source = subdirs[0] if subdirs else extract_dir

    dataset = Path("dataset")
    dataset.mkdir(exist_ok=True)

    # Move images and labels
    for split in ["train", "valid", "test"]:
        src_split = source / split
        if not src_split.exists():
            continue
        # Roboflow uses "valid" but YOLOv8 expects "val"
        dest_split = "val" if split == "valid" else split

        for subfolder in ["images", "labels"]:
            src = src_split / subfolder
            dst = dataset / subfolder / dest_split
            if src.exists():
                dst.mkdir(parents=True, exist_ok=True)
                for f in src.iterdir():
                    shutil.copy2(f, dst / f.name)

    shutil.rmtree(extract_dir)
    print(f"[✓] Extracted and organized into ./dataset/")
    return True


def verify_dataset() -> bool:
    """Verify dataset structure is correct for YOLOv8."""
    required = [
        "dataset/images/train",
        "dataset/images/val",
        "dataset/labels/train",
        "dataset/labels/val",
    ]
    all_ok = True
    for path in required:
        count = len(list(Path(path).glob("*"))) if Path(path).exists() else 0
        status = "✓" if count > 0 else "✗ MISSING"
        print(f"  [{status}] {path}  ({count} files)")
        if count == 0:
            all_ok = False
    return all_ok


def update_yaml_path():
    """Update only the path line in data.yaml."""
    yaml_path = Path("data.yaml")
    abs_path = str(Path("./dataset").resolve()).replace("\\", "/")
    lines = yaml_path.read_text(encoding="utf-8").splitlines()
    new_lines = [f"path: {abs_path}" if l.startswith("path:") else l for l in lines]
    yaml_path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
    print("[✓] data.yaml path updated")


def print_manual_instructions():
    print("""
  ── Manual Download Instructions ──────────────────────────
  1. Open this link in your browser:
     https://universe.roboflow.com/search?q=indian+traffic+sign

  2. Pick any dataset with 'Indian Traffic Signs'
     Recommended: search 'indian traffic sign detection yolov8'

  3. Click the dataset → Click 'Download Dataset'

  4. Select format: YOLOv8

  5. Choose 'download zip to computer'

  6. Move the downloaded .zip file into this folder:
     c:\\Indian traffic  sign detection\\

  7. Run this script again:
     python dataset_prep.py
  ──────────────────────────────────────────────────────────
""")


if __name__ == "__main__":
    print("=" * 55)
    print("  Indian Traffic Sign Detection - Dataset Setup")
    print("=" * 55)

    # Check if zip already exists for manual extraction
    zips = list(Path(".").glob("*.zip"))
    if zips:
        print(f"\n[✓] Found zip file: {zips[0].name}")
        print("Extracting manually downloaded dataset...")
        if extract_manual_zip():
            update_yaml_path()
    else:
        print("\nGet a FREE Roboflow API key at: https://roboflow.com")
        print("Login → Profile icon → Settings → API Keys\n")
        api_key = input("Enter Roboflow API key (or press Enter for manual): ").strip()

        if api_key:
            print("\nTrying to download dataset...")
            success = try_roboflow_download(api_key)
            if success:
                update_yaml_path()
            else:
                print("\n[!] All auto-download attempts failed.")
                print_manual_instructions()
        else:
            print_manual_instructions()

    print("\nVerifying dataset structure...")
    if Path("dataset").exists():
        ok = verify_dataset()
        if ok:
            print("\n[✓] Dataset ready!  →  Run: python train.py --model n --epochs 100 --batch 16")
        else:
            print("\n[!] Some folders are missing. Follow manual instructions above.")
    else:
        print("[!] dataset/ folder not found.")
        print_manual_instructions()
