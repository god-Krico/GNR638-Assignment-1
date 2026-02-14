import argparse
import json
import time
from framework.dataset import scan_image_folder_dataset, load_batch


from framework.io import save_linear

from framework.layers import Linear
from framework.tensor import Tensor
from framework.ops import softmax_cross_entropy_with_logits
from framework.optim import SGD

def flatten_tensor(x: Tensor) -> Tensor:
    # x.data is already a flat list; just change shape to [N]
    n = len(x.data)
    return Tensor(x.data, [n], requires_grad=x.requires_grad)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("train_dataset_dir", help="Parent directory of training dataset (image-folder format)")
    p.add_argument("model_config_path", help="Path to model configuration file")
    args = p.parse_args()

    cfg = json.load(open(args.model_config_path, "r"))

    in_dim = int(cfg["in_dim"])
    num_classes = int(cfg["num_classes"])
    lr = float(cfg["lr"])
    epochs = int(cfg["epochs"])

    model = Linear(in_dim, num_classes)
    opt = SGD(model.parameters(), lr=lr)

    # ---- Real image dataset (scan once) ----
    class_names, samples, scan_sec = scan_image_folder_dataset(args.train_dataset_dir)

    # Choose grayscale using config (recommended to add this in your config json)
    grayscale = bool(cfg.get("grayscale", True))
    batch_size = int(cfg.get("batch_size", 64))

    # ---- Measure dataset loading time (disk -> 32x32 Tensor) for 1 batch ----
    t0 = time.perf_counter()
    xb, yb = load_batch(samples, start=0, batch_size=batch_size, grayscale=grayscale)
    t1 = time.perf_counter()
    print("dataset_load_time_sec:", round(t1 - t0, 4))

    
    

    print("TRAIN invoked")
    print("train_dataset_dir:", args.train_dataset_dir)
    print("model_config_path:", args.model_config_path)

    for ep in range(epochs):
        total_loss = 0.0
        seen = 0

        for start in range(0, len(samples), batch_size):
            xb, yb = load_batch(samples, start=start, batch_size=batch_size, grayscale=grayscale)

            for xi, yi in zip(xb, yb):
                opt.zero_grad()
                xi = flatten_tensor(xi)
                logits = model(xi)
                loss = softmax_cross_entropy_with_logits(logits, yi)
                loss.backward()
                opt.step()
                total_loss += loss.data[0]
                seen += 1

        print("epoch", ep, "loss", total_loss / max(1, seen))


        weights_out = cfg.get("weights_out", "weights.json")
    
    save_linear(model, weights_out)
    print("saved_weights:", weights_out)

if __name__ == "__main__":
    main()
