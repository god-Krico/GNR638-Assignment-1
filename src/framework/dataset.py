import os
import time

def scan_image_folder_dataset(parent_dir: str):
    t0 = time.time()

    class_names = []
    samples = []  # list of (image_path, label_index)

    for name in sorted(os.listdir(parent_dir)):
        class_dir = os.path.join(parent_dir, name)
        if not os.path.isdir(class_dir):
            continue
        class_idx = len(class_names)
        class_names.append(name)

        for fn in sorted(os.listdir(class_dir)):
            if fn.lower().endswith(".png"):
                samples.append((os.path.join(class_dir, fn), class_idx))

    t1 = time.time()
    loading_time_sec = t1 - t0
    return class_names, samples, loading_time_sec

import cv2

from .tensor import Tensor

def load_image_as_tensor_32x32(path: str, grayscale: bool) -> Tensor:
    if grayscale:
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise ValueError(f"Failed to read image: {path}")
        img = cv2.resize(img, (32, 32), interpolation=cv2.INTER_AREA)
        data = img.flatten().tolist()
        return Tensor(data, [1, 32, 32], requires_grad=False)
    else:
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"Failed to read image: {path}")

        img = cv2.resize(img, (32, 32), interpolation=cv2.INTER_AREA)

        # Convert BGR → RGB
        img = img[:, :, ::-1]

        # Convert to CHW format explicitly
        r = img[:, :, 0]
        g = img[:, :, 1]
        b = img[:, :, 2]

        data = r.reshape(-1).tolist() + \
            g.reshape(-1).tolist() + \
            b.reshape(-1).tolist()

        return Tensor(data, [3, 32, 32], requires_grad=False)

import time

def time_load_n_samples(parent_dir: str, n: int, grayscale: bool):
    class_names, samples, _ = scan_image_folder_dataset(parent_dir)
    n = min(n, len(samples))

    t0 = time.perf_counter()
    for i in range(n):
        path, _ = samples[i]
        _ = load_image_as_tensor_32x32(path, grayscale=grayscale)
    t1 = time.perf_counter()

    return n, (t1 - t0), len(class_names), len(samples)

def load_batch(samples, start: int, batch_size: int, grayscale: bool):
    end = min(start + batch_size, len(samples))
    xs = []
    ys = []
    for i in range(start, end):
        path, label = samples[i]
        xs.append(load_image_as_tensor_32x32(path, grayscale=grayscale))
        ys.append(label)
    return xs, ys
