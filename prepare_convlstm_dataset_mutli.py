import os
import cv2
import h5py
import numpy as np
from tqdm import tqdm

# CONFIGURACIÓN GENERAL
DATASETS = [
    "dataset/outdoor_forward_1_davis_with_gt",
    "dataset/outdoor_forward_5_davis_with_gt",
    "dataset/outdoor_forward_3_davis_with_gt"
]
SEQUENCE_LENGTH = 10
IMG_SHAPE = (100, 100)
OUTPUT_H5 = "dataset_UHZ_FPV_100.h5"

# ==============================
def load_image_sequence(img_dir, image_txt):
    images, timestamps = [], []
    with open(image_txt, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = line.split()
            if len(parts) >= 3:
                try:
                    timestamp = float(parts[1])
                    image_name = os.path.basename(parts[2])
                    filename = os.path.join(img_dir, image_name)
                    if not os.path.exists(filename):
                        print(f"[WARN] No se encontró: {filename}")
                        continue
                    img = cv2.imread(filename, cv2.IMREAD_GRAYSCALE)
                    if img is not None:
                        img = cv2.resize(img, IMG_SHAPE)
                        images.append(img)
                        timestamps.append(timestamp)
                except ValueError:
                    continue
    return np.array(images), np.array(timestamps)

def load_groundtruth(path):
    data = []
    with open(path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            try:
                parts = list(map(float, line.split()))
                data.append(parts)
            except ValueError:
                continue
    return np.array(data)

def load_imu(path):
    imu_data = []
    with open(path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            try:
                parts = list(map(float, line.split()))
                imu_data.append(parts)
            except ValueError:
                continue
    return np.array(imu_data)

def create_sequences(images, imu_data, groundtruth, sequence_len):
    X_img, X_imu, Y = [], [], []
    total = len(images)
    if total <= sequence_len:
        print(f"[WARN] Dataset demasiado corto: {total} imágenes. Omitido.")
        return None, None, None

    for i in range(total - sequence_len):
        seq_imgs = images[i:i + sequence_len]
        seq_imus = imu_data[i:i + sequence_len]
        label = groundtruth[i + sequence_len]
        X_img.append(seq_imgs)
        X_imu.append(seq_imus)
        Y.append(label)

    return (
        np.array(X_img)[..., np.newaxis] / 255.0,
        np.array(X_imu),
        np.array(Y)
    )

def save_to_h5(X_img, X_imu, Y, out_path):
    with h5py.File(out_path, 'w') as f:
        f.create_dataset("X_img", data=X_img)
        f.create_dataset("X_imu", data=X_imu)
        f.create_dataset("Y", data=Y)
    print(f"[✔] Dataset guardado en: {out_path}")

# ==============================
# MAIN
# ==============================
if __name__ == "__main__":
    all_X_img, all_X_imu, all_Y = [], [], []

    for dataset_path in DATASETS:
        print(f"[INFO] Procesando dataset: {dataset_path}")
        IMG_DIR = os.path.join(dataset_path, "img")
        IMAGE_TXT = os.path.join(dataset_path, "images.txt")
        GROUNDTRUTH_TXT = os.path.join(dataset_path, "groundtruth.txt")
        IMU_TXT = os.path.join(dataset_path, "imu.txt")

        images, _ = load_image_sequence(IMG_DIR, IMAGE_TXT)
        groundtruth = load_groundtruth(GROUNDTRUTH_TXT)
        imu = load_imu(IMU_TXT)

        min_len = min(len(images), len(groundtruth), len(imu))
        if min_len <= SEQUENCE_LENGTH:
            print(f"[WARN] Insuficientes muestras ({min_len}) en {dataset_path}. Omitido.")
            continue

        images = images[:min_len]
        groundtruth = groundtruth[:min_len]
        imu = imu[:min_len]

        X_img, X_imu, Y = create_sequences(images, imu, groundtruth, SEQUENCE_LENGTH)
        if X_img is None:  # se omitió
            continue

        all_X_img.append(X_img)
        all_X_imu.append(X_imu)
        all_Y.append(Y)

    # Concatenar todos los datasets
    X_img_total = np.concatenate(all_X_img, axis=0)
    X_imu_total = np.concatenate(all_X_imu, axis=0)
    Y_total = np.concatenate(all_Y, axis=0)

    print(f"[✔] Dataset total:")
    print(f" - X_img: {X_img_total.shape}")
    print(f" - X_imu: {X_imu_total.shape}")
    print(f" - Y: {Y_total.shape}")

    save_to_h5(X_img_total, X_imu_total, Y_total, OUTPUT_H5)
