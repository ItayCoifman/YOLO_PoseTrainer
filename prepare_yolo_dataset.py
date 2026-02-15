"""
Prepare HR-LSPET dataset for Ultralytics YOLO-pose training
This script creates the proper directory structure and converts COCO annotations to YOLO format
"""
import os
import shutil
import json
import argparse
from pathlib import Path
from ultralytics.data.converter import convert_coco


def generate_flip_indices(kepoints):
    """Generate flip indices for keypoints based on their names"""
    flip_indices = []
    for idx, name in enumerate(kepoints):
        if name.startswith("right"):
            flip_name = name.replace("right", "left")
        elif name.startswith("left"):
            flip_name = name.replace("left", "right")
        else:
            flip_name = name  # No change for central keypoints like neck, head_top
        flip_idx = kepoints.index(flip_name) if flip_name in kepoints else idx
        flip_indices.append(flip_idx)
    print("Flip indices for keypoints:")
    for idx, name in enumerate(kepoints):
        print(f"  {idx}: {name} -> {flip_indices[idx]}: {kepoints[flip_indices[idx]]}")
    return flip_indices


def create_yolo_structure(base_dir):
    """Create directory structure for YOLO training"""
    # remove existing directory if it exists
    if os.path.exists(base_dir):
        print(f"Output directory '{base_dir}' already exists. Removing it...")
        shutil.rmtree(base_dir)
    base_dir = Path(base_dir)

    # Create directories
    dirs = {
        'train_images': base_dir / "images" / "train",
        'val_images': base_dir / "images" / "val",
        'train_labels': base_dir / "labels" / "train",
        'val_labels': base_dir / "labels" / "val",
    }

    return base_dir, dirs


def split_dataset(coco_json_path, train_ratio=0.9):
    """
    Split dataset into train/val and create separate COCO JSON files

    Args:
        coco_json_path: Path to COCO JSON file
        train_ratio: Ratio of training data (default 0.9 = 90% train, 10% val)
    """
    print("Loading COCO annotations...")
    with open(coco_json_path, 'r') as f:
        coco_data = json.load(f)

    total_images = len(coco_data['images'])
    train_count = int(total_images * train_ratio)

    print(f"Total images: {total_images}")
    print(f"Train: {train_count}, Val: {total_images - train_count}")

    # Split images and annotations
    train_images = coco_data['images'][:train_count]
    val_images = coco_data['images'][train_count:]

    train_image_ids = {img['id'] for img in train_images}
    val_image_ids = {img['id'] for img in val_images}

    train_annotations = [ann for ann in coco_data['annotations'] if ann['image_id'] in train_image_ids]
    val_annotations = [ann for ann in coco_data['annotations'] if ann['image_id'] in val_image_ids]

    # Create train COCO JSON
    train_coco = {
        'info': coco_data['info'],
        'licenses': coco_data['licenses'],
        'images': train_images,
        'annotations': train_annotations,
        'categories': coco_data['categories']
    }

    # Create val COCO JSON
    val_coco = {
        'info': coco_data['info'],
        'licenses': coco_data['licenses'],
        'images': val_images,
        'annotations': val_annotations,
        'categories': coco_data['categories']
    }

    return train_coco, val_coco, train_images, val_images


def copy_images(image_list, source_dir, dest_dir):
    """Copy images to destination directory"""
    Path(dest_dir).mkdir(parents=True, exist_ok=True)
    print(f"Copying {len(image_list)} images to {dest_dir}...")

    for img_info in image_list:
        src_path = Path(source_dir) / img_info['file_name']
        dst_path = Path(dest_dir) / img_info['file_name']

        if src_path.exists():
            shutil.copy2(src_path, dst_path)
        else:
            print(f"Warning: {src_path} not found")

    print(f"Copied {len(image_list)} images")


def main(args):
    # Paths
    dataset_root = Path(args.dataset_root)
    coco_json = str(dataset_root / args.coco_json)
    source_images = str(dataset_root / args.source_images)

    print("=" * 60)
    print(f"Convertion to YOLO-pose Dataset Preparation")
    print("=" * 60)

    # Step 1: Create directory structure
    print("\n1. Creating YOLO directory structure...")
    base_dir, dirs = create_yolo_structure(args.base_dir)
    print(f"   Created: {base_dir}/")

    # Step 2: Split dataset
    print("\n2. Splitting dataset into train/val...")
    train_coco, val_coco, train_images, val_images = split_dataset(coco_json, train_ratio=args.train_ratio)

    # Step 3: Save split COCO JSONs
    print("\n3. Saving train and val COCO annotations...")
    temp_ann_path = Path('annotations')
    temp_ann_path.mkdir(parents=True, exist_ok=True)
    train_json_path = temp_ann_path / "instances_train.json"
    val_json_path = temp_ann_path / "instances_val.json"

    with open(train_json_path, 'w') as f:
        json.dump(train_coco, f)
    print(f"   Saved: {train_json_path}")

    with open(val_json_path, 'w') as f:
        json.dump(val_coco, f)
    print(f"   Saved: {val_json_path}")

    # Step 4: Convert COCO to YOLO format
    print("\n4. Converting COCO annotations to YOLO format...")
    convert_coco(
        labels_dir=str(temp_ann_path),
        save_dir=str(base_dir),
        use_keypoints=True,
        use_segments=False,
        cls91to80=False
    )
    # delete the annotations directory after conversion to save space
    shutil.rmtree(temp_ann_path)
    print("   COCO data converted successfully.")

    # Step 5: Copy images
    print("\n5. Copying images...")
    copy_images(train_images, source_images, str(dirs['train_images']))
    copy_images(val_images, source_images, str(dirs['val_images']))

    # Step 6: Create YAML config file
    print("\n6. Creating YAML configuration file...")
    pose_info = train_coco['categories'][0]
    keypoints_str = "\n".join([f"  {idx}: {name}" for idx, name in enumerate(pose_info['keypoints'])])
    links_str = "\n".join([f"  - {link}" for link in pose_info['skeleton']])
    yaml_content = f"""# Dataset configuration for YOLO-pose training
path: {base_dir.absolute()}  # dataset root dir
train: images/train  # train images (relative to 'path')
val: images/val  # val images (relative to 'path')

# Keypoints
kpt_shape: [{len(pose_info['keypoints'])}, 3]  # number of keypoints, number of dims (x, y, visibility)
flip_idx: {generate_flip_indices(pose_info['keypoints'])}  # indices for horizontal flipping

# Classes
names:
  0: {pose_info['name']}

# Keypoint names and connections
keypoint_names:
{keypoints_str}


# Skeleton connections for visualization [start_point, end_point]
skeleton:
{links_str}
"""

    yaml_path = base_dir / args.yaml_name
    with open(yaml_path, 'w') as f:
        f.write(yaml_content)
    print(f"   Saved: {yaml_path}")

    print("\n" + "=" * 60)
    print("Dataset preparation complete!")
    print("=" * 60)
    print(f"\nDataset location: {base_dir.absolute()}")
    print(f"Config file: {yaml_path.absolute()}")
    print("\nNext steps:")
    print("1. Verify the YOLO label files were created in:")
    print(f"   - {dirs['train_labels']}")
    print(f"   - {dirs['val_labels']}")
    print("\n2. Train the model with:")
    print(f"   from ultralytics import YOLO")
    print(f"   model = YOLO('yolov8n-pose.pt')")
    print(f"   model.train(data='{yaml_path.absolute()}', epochs=100, imgsz=640)")


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description='Prepare Dataset for Ultralytics YOLO-pose training from COCO annotations',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    parser.add_argument(
        '--base-dir',
        type=str,
        default='yolo_dataset',
        help='Base directory for the YOLO dataset (will be created if it does not exist)'
    )

    parser.add_argument(
        '--dataset-root',
        type=str,
        default=r'D:\Datasets\hr-lspet',
        help='Root directory of the HR-LSPET dataset'
    )

    parser.add_argument(
        '--coco-json',
        type=str,
        default='annotations.json',
        help='Name of the COCO JSON file (relative to dataset-root)'
    )

    parser.add_argument(
        '--source-images',
        type=str,
        default='images',
        help='Name of the source images directory (relative to dataset-root)'
    )

    parser.add_argument(
        '--train-ratio',
        type=float,
        default=0.9,
        help='Ratio of training data (e.g., 0.9 = 90%% train, 10%% val)'
    )

    parser.add_argument(
        '--yaml-name',
        type=str,
        default='cfg.yaml',
        help='Name of the YAML configuration file'
    )

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(args)
