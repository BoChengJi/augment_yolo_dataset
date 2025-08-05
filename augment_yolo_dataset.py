import os
import cv2
import glob
import random
import numpy as np
from shutil import rmtree, os.makedirs

# ==== 常數設定 ====
IMAGE_EXT = ['.png']
OUTPUT_DIR = 'augmented'
OUTPUT_IMG_DIR = os.path.join(OUTPUT_DIR, 'images')
OUTPUT_LABEL_DIR = os.path.join(OUTPUT_DIR, 'labels')

# ==== 資料處理函式 ====

def load_yolo_labels(label_path):
    labels = []
    with open(label_path, 'r') as f:
        for line in f.readlines():
            parts = line.strip().split()
            cls = int(parts[0])
            x, y, w, h = map(float, parts[1:])
            labels.append([cls, x, y, w, h])
    return labels

def save_yolo_labels(label_path, labels):
    with open(label_path, 'w') as f:
        for label in labels:
            cls, x, y, w, h = label
            f.write(f"{cls} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n")

def apply_color_jitter(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 1] *= random.uniform(0.8, 1.2)
    hsv[..., 2] *= random.uniform(0.8, 1.2)
    hsv = np.clip(hsv, 0, 255)
    img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    return img

def horizontal_flip(img, labels):
    img = cv2.flip(img, 1)
    new_labels = []
    for cls, x, y, w, h in labels:
        new_labels.append([cls, 1 - x, y, w, h])
    return img, new_labels

def random_affine(img, labels):
    h, w = img.shape[:2]
    angle = random.uniform(-10, 10)
    scale = random.uniform(0.9, 1.1)
    tx = random.uniform(-0.05 * w, 0.05 * w)
    ty = random.uniform(-0.05 * h, 0.05 * h)

    M = cv2.getRotationMatrix2D((w/2, h/2), angle, scale)
    M[0, 2] += tx
    M[1, 2] += ty

    img = cv2.warpAffine(img, M, (w, h))
    new_labels = []
    for cls, x, y, bw, bh in labels:
        cx = x * w
        cy = y * h
        coords = np.array([[[cx, cy]]], dtype=np.float32)
        new_coords = cv2.transform(coords, M)[0][0]
        new_x = new_coords[0] / w
        new_y = new_coords[1] / h
        if 0 <= new_x <= 1 and 0 <= new_y <= 1:
            new_labels.append([cls, new_x, new_y, bw, bh])
    return img, new_labels

def cutout(img, labels, num_holes=3):
    h, w = img.shape[:2]
    for _ in range(num_holes):
        hole_w = random.randint(w // 10, w // 5)
        hole_h = random.randint(h // 10, h // 5)
        x1 = random.randint(0, w - hole_w)
        y1 = random.randint(0, h - hole_h)
        img[y1:y1+hole_h, x1:x1+hole_w] = 0
    return img, labels

def mixup(img1, labels1, img2, labels2):
    alpha = 0.5
    img_mix = cv2.addWeighted(img1, alpha, img2, 1 - alpha, 0)
    labels = labels1 + labels2
    return img_mix, labels

def mosaic(images, labels_list, size=640):
    imgs = [cv2.resize(img, (size//2, size//2)) for img in images]
    output_img = np.zeros((size, size, 3), dtype=np.uint8)

    output_img[:size//2, :size//2] = imgs[0]
    output_img[:size//2, size//2:] = imgs[1]
    output_img[size//2:, :size//2] = imgs[2]
    output_img[size//2:, size//2:] = imgs[3]

    combined_labels = []
    shifts = [(0, 0), (0.5, 0), (0, 0.5), (0.5, 0.5)]
    for i, labels in enumerate(labels_list):
        for cls, x, y, w, h in labels:
            new_x = (x / 2) + shifts[i][0]
            new_y = (y / 2) + shifts[i][1]
            new_w = w / 2
            new_h = h / 2
            combined_labels.append([cls, new_x, new_y, new_w, new_h])
    return output_img, combined_labels

# ==== 主流程 ====

def augment_dataset(folder_path):
    image_paths = [f for f in glob.glob(os.path.join(folder_path, '*.png'))]

    if os.path.exists(OUTPUT_DIR):
        rmtree(OUTPUT_DIR)
    os.makedirs(OUTPUT_IMG_DIR)
    os.makedirs(OUTPUT_LABEL_DIR)

    for idx, img_path in enumerate(image_paths):
        fname = os.path.splitext(os.path.basename(img_path))[0]
        label_path = os.path.join(folder_path, f"{fname}.txt")
        if not os.path.exists(label_path):
            continue

        img = cv2.imread(img_path)
        labels = load_yolo_labels(label_path)

        # Flip
        img_f, labels_f = horizontal_flip(img.copy(), labels)
        cv2.imwrite(f"{OUTPUT_IMG_DIR}/{fname}_flip.png", img_f)
        save_yolo_labels(f"{OUTPUT_LABEL_DIR}/{fname}_flip.txt", labels_f)

        # Color jitter
        img_cj = apply_color_jitter(img.copy())
        cv2.imwrite(f"{OUTPUT_IMG_DIR}/{fname}_cj.png", img_cj)
        save_yolo_labels(f"{OUTPUT_LABEL_DIR}/{fname}_cj.txt", labels)

        # Affine
        img_af, labels_af = random_affine(img.copy(), labels)
        cv2.imwrite(f"{OUTPUT_IMG_DIR}/{fname}_affine.png", img_af)
        save_yolo_labels(f"{OUTPUT_LABEL_DIR}/{fname}_affine.txt", labels_af)

        # Cutout
        img_co, labels_co = cutout(img.copy(), labels)
        cv2.imwrite(f"{OUTPUT_IMG_DIR}/{fname}_cutout.png", img_co)
        save_yolo_labels(f"{OUTPUT_LABEL_DIR}/{fname}_cutout.txt", labels_co)

        # MixUp
        other_img_path = random.choice(image_paths)
        if other_img_path != img_path:
            other_fname = os.path.splitext(os.path.basename(other_img_path))[0]
            other_label_path = os.path.join(folder_path, f"{other_fname}.txt")
            if os.path.exists(other_label_path):
                img2 = cv2.imread(other_img_path)
                labels2 = load_yolo_labels(other_label_path)
                img_mx, labels_mx = mixup(img.copy(), labels, img2, labels2)
                cv2.imwrite(f"{OUTPUT_IMG_DIR}/{fname}_mixup.png", img_mx)
                save_yolo_labels(f"{OUTPUT_LABEL_DIR}/{fname}_mixup.txt", labels_mx)

        # Mosaic
        imgs, lbls = [img], [labels]
        while len(imgs) < 4:
            choice = random.choice(image_paths)
            choice_fname = os.path.splitext(os.path.basename(choice))[0]
            choice_label_path = os.path.join(folder_path, f"{choice_fname}.txt")
            if os.path.exists(choice_label_path):
                imgs.append(cv2.imread(choice))
                lbls.append(load_yolo_labels(choice_label_path))
        img_mos, labels_mos = mosaic(imgs, lbls)
        cv2.imwrite(f"{OUTPUT_IMG_DIR}/{fname}_mosaic.png", img_mos)
        save_yolo_labels(f"{OUTPUT_LABEL_DIR}/{fname}_mosaic.txt", labels_mos)

    print(f"\n✅ 擴充完成，輸出到：{OUTPUT_IMG_DIR} 和 {OUTPUT_LABEL_DIR}")

# ==== 執行 ====

if __name__ == "__main__":
    import sys
    if len(sys.argv) != 2:
        print("❗ 請提供資料夾路徑，例如：python augment_yolo_dataset.py your_dataset/")
        sys.exit(1)

    dataset_path = sys.argv[1]
    augment_dataset(dataset_path)