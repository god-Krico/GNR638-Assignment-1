import argparse

import json


from framework.layers import Linear
from framework.tensor import Tensor
from framework.io import load_linear

def main():
    p = argparse.ArgumentParser()
    p.add_argument("test_dataset_dir", help="Parent directory of hidden test dataset (image-folder format)")
    p.add_argument("weights_path", help="Path to saved weights from training")
    args = p.parse_args()

    # hardcoded part removed - now we load model config from saved weights file
    obj = json.load(open(args.weights_path, "r"))
    meta = obj["meta"]
    model = Linear(int(meta["in_dim"]), int(meta["out_dim"]))
    load_linear(model, args.weights_path)


    # Dummy forward just to confirm weights load + model runs
    x = Tensor([1.0, 2.0], [2])
    logits = model(x)

    print("EVAL invoked")
    print("test_dataset_dir:", args.test_dataset_dir)
    print("weights_path:", args.weights_path)
    print("logits:", logits.data)

if __name__ == "__main__":
    main()
