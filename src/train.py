# import argparse
# import json
# import time

# from framework.dataset import scan_image_folder_dataset, load_image_as_tensor_32x32
# from framework.models import SimpleCNN
# from framework.ops import softmax_cross_entropy_with_logits
# from framework.optim import SGD
# from framework.io import save_cnn


# def main():
#     p = argparse.ArgumentParser()
#     p.add_argument("train_dataset_dir", help="Parent directory of training dataset")
#     p.add_argument("model_config_path", help="Path to model configuration file")
#     args = p.parse_args()

#     cfg = json.load(open(args.model_config_path, "r"))

#     num_classes = int(cfg["num_classes"])
#     lr = float(cfg["lr"])
#     epochs = int(cfg["epochs"])
#     batch_size = int(cfg.get("batch_size", 32))
#     grayscale = bool(cfg.get("grayscale", True))
#     weights_out = cfg.get("weights_out", "weights.json")

#     in_channels = 1 if grayscale else 3
#     model = SimpleCNN(in_channels, num_classes)
#     opt = SGD(model.parameters(), lr=lr)

#     # ---- Scan dataset once ----
#     class_names, samples, scan_sec = scan_image_folder_dataset(args.train_dataset_dir)

#     print("dataset_scan_time_sec:", round(scan_sec, 4))
#     print("Caching dataset into RAM...")

#     # ---- RAM Caching ----
#     t0 = time.perf_counter()

#     cached_data = []
#     for path, label in samples:
#         x = load_image_as_tensor_32x32(path, grayscale=grayscale)
#         cached_data.append((x, label))

#     t1 = time.perf_counter()
#     print("dataset_cache_time_sec:", round(t1 - t0, 4))
#     print("Total samples cached:", len(cached_data))

#     print("TRAIN invoked")
#     print("train_dataset_dir:", args.train_dataset_dir)
#     print("model_config_path:", args.model_config_path)

#     # ---- Training Loop ----
#     for ep in range(epochs):
#         total_loss = 0.0
#         seen = 0

#         ep_start = time.perf_counter()

#         for start in range(0, len(cached_data), batch_size):
#             batch = cached_data[start:start + batch_size]

#             for xi, yi in batch:
#                 opt.zero_grad()

#                 logits = model(xi)
#                 loss = softmax_cross_entropy_with_logits(logits, yi)

#                 loss.backward()
#                 opt.step()

#                 total_loss += loss.data[0]
#                 seen += 1

#             # Optional progress print every 1000 samples
#             if seen % 1000 == 0:
#                 print(f"Processed {seen} samples | " f"avg_loss{total_loss /seen:.4f}")

#         ep_end = time.perf_counter()

#         print(
#             f"epoch {ep} "
#             f"loss {total_loss / max(1, seen):.6f} "
#             f"time_sec {round(ep_end - ep_start, 2)}"
#         )

#     # ---- Save model ----
#     save_cnn(model, weights_out)
#     print("saved_weights:", weights_out)


# if __name__ == "__main__":
#     main()


import argparse
import json
import time
import random
import matplotlib.pyplot as plt

from framework.dataset import scan_image_folder_dataset, load_image_as_tensor_32x32
from framework.models import SimpleCNN
from framework.ops import softmax_cross_entropy_with_logits
from framework.optim import SGD
from framework.io import save_cnn


def main():
    p = argparse.ArgumentParser()
    p.add_argument("train_dataset_dir", help="Parent directory of training dataset")
    p.add_argument("model_config_path", help="Path to model configuration file")
    args = p.parse_args()

    cfg = json.load(open(args.model_config_path, "r"))

    num_classes = int(cfg["num_classes"])
    lr = float(cfg["lr"])
    epochs = int(cfg["epochs"])
    batch_size = int(cfg.get("batch_size", 64))
    grayscale = bool(cfg.get("grayscale", True))
    weights_out = cfg.get("weights_out", "weights.json")

    in_channels = 1 if grayscale else 3
    model = SimpleCNN(in_channels, num_classes)
    opt = SGD(model.parameters(), lr=lr)

    # ---- Scan dataset ----
    class_names, samples, scan_sec = scan_image_folder_dataset(args.train_dataset_dir)
    print("dataset_scan_time_sec:", round(scan_sec, 4))
    print("Caching dataset into RAM...")

    # ---- RAM Caching ----
    t0 = time.perf_counter()
    cached_data = []

    for path, label in samples:
        x = load_image_as_tensor_32x32(path, grayscale=grayscale)
        cached_data.append((x, label))

    t1 = time.perf_counter()

    print("dataset_cache_time_sec:", round(t1 - t0, 4))
    print("Total samples cached:", len(cached_data))

    # ---- Shuffle Dataset ----
    random.shuffle(cached_data)

    # ---- Logging ----
    history = {
        "loss": [],
        "train_acc": []
    }

    print("TRAIN invoked")

    # ---- Training Loop ----
    for ep in range(epochs):
        total_loss = 0.0
        seen = 0
        correct = 0

        ep_start = time.perf_counter()

        for start in range(0, len(cached_data), batch_size):
            batch = cached_data[start:start + batch_size]

            for xi, yi in batch:
                opt.zero_grad()

                logits = model(xi)
                loss = softmax_cross_entropy_with_logits(logits, yi)

                loss.backward()
                opt.step()

                total_loss += loss.data[0]
                seen += 1

                pred = logits.data.index(max(logits.data))
                if pred == yi:
                    correct += 1

            if seen % 100 == 0:
                print(
                    f"Processed {seen} samples | "
                    f"avg_loss {total_loss / seen:.4f}"
                )

        train_loss = total_loss / seen
        train_acc = correct / seen

        ep_end = time.perf_counter()

        print(
            f"epoch {ep} "
            f"loss {train_loss:.6f} "
            f"train_acc {train_acc:.4f} "
            f"time_sec {round(ep_end - ep_start, 2)}"
        )

        history["loss"].append(train_loss)
        history["train_acc"].append(train_acc)

    # ---- Save Model ----
    save_cnn(model, weights_out)
    print("saved_weights:", weights_out)

    # ---- Save Logs ----
    with open("training_log.json", "w") as f:
        json.dump(history, f)

    # ---- Plotting ----
    epochs_range = range(len(history["loss"]))

    plt.figure()
    plt.plot(epochs_range, history["loss"])
    plt.title("Training Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.savefig("loss_plot.png")

    plt.figure()
    plt.plot(epochs_range, history["train_acc"])
    plt.title("Training Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.savefig("train_accuracy_plot.png")

    print("Plots saved: loss_plot.png, train_accuracy_plot.png")


if __name__ == "__main__":
    main()



