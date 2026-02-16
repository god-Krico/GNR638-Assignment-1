# # import argparse

# # import json


# # from framework.layers import Linear
# # from framework.tensor import Tensor
# # from framework.io import load_linear

# # def main():
# #     p = argparse.ArgumentParser()
# #     p.add_argument("test_dataset_dir", help="Parent directory of hidden test dataset (image-folder format)")
# #     p.add_argument("weights_path", help="Path to saved weights from training")
# #     args = p.parse_args()

# #     # hardcoded part removed - now we load model config from saved weights file
# #     obj = json.load(open(args.weights_path, "r"))
# #     meta = obj["meta"]
# #     model = Linear(int(meta["in_dim"]), int(meta["out_dim"]))
# #     load_linear(model, args.weights_path)


# #     # Dummy forward just to confirm weights load + model runs
# #     x = Tensor([1.0, 2.0], [2])
# #     logits = model(x)

# #     print("EVAL invoked")
# #     print("test_dataset_dir:", args.test_dataset_dir)
# #     print("weights_path:", args.weights_path)
# #     print("logits:", logits.data)

# # if __name__ == "__main__":
# #     main()

# import argparse
# import json

# from framework.models import SimpleCNN
# from framework.io import load_cnn
# from framework.dataset import scan_image_folder_dataset, load_batch
# from framework.ops import relu, maxpool2x2
# from framework.tensor import Tensor


# def flatten_tensor(x: Tensor) -> Tensor:
#     return Tensor(x.data, [len(x.data)], requires_grad=x.requires_grad)


# def main():
#     p = argparse.ArgumentParser()
#     p.add_argument("test_dataset_dir", help="Parent directory of hidden test dataset (image-folder format)")
#     p.add_argument("weights_path", help="Path to saved weights from training")
#     args = p.parse_args()

#     # ---- Load saved weights file ----
#     obj = json.load(open(args.weights_path, "r"))

#     # Detect model info
#     num_classes = len(obj["fc_b"]["data"])
#     in_channels = obj["conv_W"]["shape"][1]

#     model = SimpleCNN(in_channels, num_classes)
#     load_cnn(model, args.weights_path)

#     # ---- Load test dataset ----
#     class_names, samples, _ = scan_image_folder_dataset(args.test_dataset_dir)
#     samples = samples[:200]

#     grayscale = (in_channels == 1)

#     correct = 0
#     total = 0

#     for start in range(0, len(samples)):
#         xb, yb = load_batch(samples, start=start, batch_size=1, grayscale=grayscale)

#         x = xb[0]
#         y_true = yb[0]

#         # Forward pass
#         logits = model(x)

#         # Prediction
#         pred = logits.data.index(max(logits.data))

#         if pred == y_true:
#             correct += 1

#         total += 1

#     accuracy = correct / max(1, total)

#     print("EVAL invoked")
#     print("test_dataset_dir:", args.test_dataset_dir)
#     print("weights_path:", args.weights_path)
#     print("accuracy:", round(accuracy, 4))


# if __name__ == "__main__":
#     main()

import argparse
import json
import time

from framework.models import SimpleCNN
from framework.io import load_cnn
from framework.dataset import scan_image_folder_dataset, load_batch


def main():
    p = argparse.ArgumentParser()
    p.add_argument("test_dataset_dir", help="Parent directory of test dataset")
    p.add_argument("weights_path", help="Path to saved weights")
    args = p.parse_args()

    # ---- Load Model ----
    obj = json.load(open(args.weights_path, "r"))

    num_classes = len(obj["fc_b"]["data"])
    in_channels = obj["conv_W"]["shape"][1]

    model = SimpleCNN(in_channels, num_classes)
    load_cnn(model, args.weights_path)

    grayscale = (in_channels == 1)

    # ---- Load Dataset ----
    class_names, samples, scan_sec = scan_image_folder_dataset(args.test_dataset_dir)

    print("dataset_scan_time_sec:", round(scan_sec, 4))
    print("Total evaluation samples:", len(samples))

    # ---- Evaluation ----
    correct = 0
    total = 0

    # Confusion matrix
    confusion = [[0 for _ in range(num_classes)] for _ in range(num_classes)]

    t0 = time.perf_counter()

    for start in range(0, len(samples)):
        xb, yb = load_batch(samples, start=start, batch_size=1, grayscale=grayscale)

        x = xb[0]
        y_true = yb[0]

        logits = model(x)
        pred = logits.data.index(max(logits.data))

        confusion[y_true][pred] += 1

        if pred == y_true:
            correct += 1

        total += 1

        if total % 5000 == 0:
            print(f"Processed {total} samples")

    t1 = time.perf_counter()

    accuracy = correct / total
    eval_time = t1 - t0

    print("\nEVALUATION COMPLETE")
    print("Accuracy:", round(accuracy, 4))
    print("Evaluation time (sec):", round(eval_time, 2))

    # ---- Save Logs ----
    eval_log = {
        "accuracy": accuracy,
        "total_samples": total,
        "eval_time_sec": eval_time
    }

    with open("evaluation_log.json", "w") as f:
        json.dump(eval_log, f)

    with open("confusion_matrix.json", "w") as f:
        json.dump(confusion, f)

    print("Saved: evaluation_log.json, confusion_matrix.json")


if __name__ == "__main__":
    main()
