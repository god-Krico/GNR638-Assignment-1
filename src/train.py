import argparse
import json

from framework.io import save_linear

from framework.layers import Linear
from framework.tensor import Tensor
from framework.ops import softmax_cross_entropy_with_logits
from framework.optim import SGD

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

    # Synthetic tiny dataset placeholder (we will replace with real image dataset loader)
    X = [Tensor([1.0, 2.0], [2]), Tensor([2.0, 1.0], [2])]
    y = [2, 1]

    print("TRAIN invoked")
    print("train_dataset_dir:", args.train_dataset_dir)
    print("model_config_path:", args.model_config_path)

    for ep in range(epochs):
        total_loss = 0.0
        for xi, yi in zip(X, y):
            opt.zero_grad()
            logits = model(xi)
            loss = softmax_cross_entropy_with_logits(logits, yi)
            loss.backward()
            opt.step()
            total_loss += loss.data[0]
        print("epoch", ep, "loss", total_loss / len(X))

        weights_out = cfg.get("weights_out", "weights.json")
    
    save_linear(model, weights_out)
    print("saved_weights:", weights_out)

if __name__ == "__main__":
    main()
