import os
import cv2
import numpy as np
from tqdm import tqdm

# ====== CONFIGURATION ======
mvtec_path = '/Users/sharingan/Desktop/Mvproject/mvtec'         # Path to the MVTec dataset
output_path = '/Users/sharingan/Desktop/Mvproject'   # Where YOLOv8 format data will be saved
image_size = (640, 640)                # Resize images if needed (YOLO prefers fixed size)
class_name = 'defect'                  # Default class name
class_id = 0                           # YOLO format: class id starting from 0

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
        if w > 2 and h > 2:  # ignore too small boxes
            boxes.append((x, y, w, h))
    return boxes

# ====== START CONVERSION ======
categories = os.listdir(mvtec_path)

for category in tqdm(categories, desc="Processing Categories"):
    cat_path = os.path.join(mvtec_path, category)
    if not os.path.isdir(cat_path):
        continue
    
    img_train_dir = os.path.join(cat_path, 'train', 'good')  # only normal images for training
    img_test_dir = os.path.join(cat_path, 'test')
    gt_dir = os.path.join(cat_path, 'ground_truth')

    # Prepare output folders
    make_dirs(os.path.join(output_path, 'images', 'train'))
    make_dirs(os.path.join(output_path, 'images', 'val'))
    make_dirs(os.path.join(output_path, 'labels', 'train'))
    make_dirs(os.path.join(output_path, 'labels', 'val'))

    # Process training normal images (no defects)
    img_list = os.listdir(img_train_dir)
    for img_name in img_list:
        img_path = os.path.join(img_train_dir, img_name)
        img = cv2.imread(img_path)
        if img is None:
                print(f"[WARNING] Could not read image: {img_path}")
                continue  # skip to next image
        img = cv2.resize(img, image_size)

        save_img_path = os.path.join(output_path, 'images', 'train', f'{category}_train_{img_name[:-4]}.jpg')
        cv2.imwrite(save_img_path, img)
        
        save_label_path = os.path.join(output_path, 'labels', 'train', f'{category}_train_{img_name[:-4]}.txt')
        open(save_label_path, 'w').close()  # Write empty label (no defects)

    # Process testing images with defects
    img_list = os.listdir(img_test_dir)
    for img_name in img_list:
        img_path = os.path.join(img_test_dir, img_name)
        if img is None:
                print(f"[WARNING] Could not read image: {img_path}")
                continue  # skip to next image
        img = cv2.resize(img, image_size)

        save_img_path = os.path.join(output_path, 'images', 'val', f'{category}_test_{img_name[:-4]}.jpg')
        cv2.imwrite(save_img_path, img)

        label_file = os.path.join(output_path, 'labels', 'val', f'{category}_test_{img_name[:-4]}.txt')

        # If defect exists
        if img_name[:-4] in os.listdir(gt_dir):
            mask_path = os.path.join(gt_dir, img_name[:-4], '000.png')  # masks are saved as 000.png
            if os.path.exists(mask_path):
                mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
                mask = cv2.resize(mask, image_size)

                bboxes = mask_to_bbox(mask)

                with open(label_file, 'w') as f:
                    for bbox in bboxes:
                        x, y, w, h = bbox
                        x_center = (x + w/2) / image_size[0]
                        y_center = (y + h/2) / image_size[1]
                        w_norm = w / image_size[0]
                        h_norm = h / image_size[1]
                        f.write(f"{class_id} {x_center:.6f} {y_center:.6f} {w_norm:.6f} {h_norm:.6f}\n")
        else:
            open(label_file, 'w').close()  # No defect = empty label