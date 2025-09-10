# File: convert_mvtec_to_yolo.py
# Script to convert MVTec AD dataset to YOLOv8 format
import os
import cv2
import numpy as np
from tqdm import tqdm

# ====== CONFIGURATION ======
mvtec_path = '/Users/sharingan/Desktop/Mvproject/mvtec_anomaly_detection'
output_path = '/Users/sharingan/Desktop/Mvproject'
image_size = (640, 640)                # YOLO input size
class_id = 0                           # YOLO class ID for 'defect'

# ====== FUNCTION TO CREATE DIRS ======
def make_dirs(path):
    if not os.path.exists(path):
        os.makedirs(path)

# ====== FUNCTION TO EXTRACT BBOX FROM MASK ======
def mask_to_bbox(mask):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if w > 2 and h > 2:  # ignore tiny boxes
            boxes.append((x, y, w, h))
    return boxes

# Create output directories
make_dirs(os.path.join(output_path, 'images', 'train'))
make_dirs(os.path.join(output_path, 'images', 'val'))
make_dirs(os.path.join(output_path, 'labels', 'train'))
make_dirs(os.path.join(output_path, 'labels', 'val'))

# Process each category
categories = [d for d in os.listdir(mvtec_path) if os.path.isdir(os.path.join(mvtec_path, d))]
for category in tqdm(categories, desc="Processing Categories"):
    cat_path = os.path.join(mvtec_path, category)
    train_dir = os.path.join(cat_path, 'train', 'good')
    test_dir = os.path.join(cat_path, 'test')
    gt_dir = os.path.join(cat_path, 'ground_truth')

    # Train (good images, no defects)
    for img_name in os.listdir(train_dir):
        img = cv2.imread(os.path.join(train_dir, img_name))
        img = cv2.resize(img, image_size)
        out_img = os.path.join(output_path, 'images', 'train', f'{category}_{img_name}')
        cv2.imwrite(out_img, img)
        open(os.path.join(output_path, 'labels', 'train', f'{category}_{img_name[:-4]}.txt'), 'w').close()

    # Validation (test images + labels)
    for img_name in os.listdir(test_dir):
        img = cv2.imread(os.path.join(test_dir, img_name))
        img = cv2.resize(img, image_size)
        out_img = os.path.join(output_path, 'images', 'val', f'{category}_{img_name}')
        cv2.imwrite(out_img, img)

        label_path = os.path.join(output_path, 'labels', 'val', f'{category}_{img_name[:-4]}.txt')
        # If ground truth exists
        mask_dir = os.path.join(gt_dir, img_name[:-4])
        if os.path.isdir(mask_dir):
            # Combine all masks
            with open(label_path, 'w') as f:
                for mask_file in os.listdir(mask_dir):
                    if mask_file.endswith('.png'):
                        mask = cv2.imread(os.path.join(mask_dir, mask_file), cv2.IMREAD_GRAYSCALE)
                        mask = cv2.resize(mask, image_size)
                        boxes = mask_to_bbox(mask)
                        for x, y, w, h in boxes:
                            x_center = (x + w/2) / image_size[0]
                            y_center = (y + h/2) / image_size[1]
                            w_norm = w / image_size[0]
                            h_norm = h / image_size[1]
                            f.write(f"{class_id} {x_center:.6f} {y_center:.6f} {w_norm:.6f} {h_norm:.6f}\n")
        else:
            open(label_path, 'w').close()

# File: yoloTrain.py
# Training script for YOLOv8 on converted dataset
type: code/python
from ultralytics import YOLO

# Load a pre-trained YOLOv8 model
model = YOLO('yolov8n.pt')

# Train the model
def main():
    model.train(
        data='defect.yaml',      # Path to YAML config
        epochs=50,               # Number of training epochs
        batch=16,                # Batch size
        imgsz=640,               # Image size
        device='cpu',            # Use 'cpu' or '0' for GPU
        optimizer='AdamW',       # Optimizer
        prune=True,              # Enable pruning
        quantize=True,           # Enable INT8 quantization
        tensorboard=True         # Enable TensorBoard logging
    )

if __name__ == '__main__':
    main()

# File: defect.yaml
# YOLOv8 configuration file for training
data:
  train: ../images/train
  val: ../images/val

nc: 1
names:
  0: defect

# Optional: requirements.txt
opencv-python>=4.11.0
ultralytics>=8.3.118
torch>=2.7.0
numpy
tqdm
