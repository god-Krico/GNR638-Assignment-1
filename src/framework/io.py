import json

def save_linear(layer, path: str):
    obj = {
        "meta": {
            "layer_type": "Linear",
            "in_dim": layer.W.shape[1],
            "out_dim": layer.W.shape[0]
        },
        "W": {"data": layer.W.data, "shape": layer.W.shape},
        "b": {"data": layer.b.data, "shape": layer.b.shape},
    }

    with open(path, "w") as f:
        json.dump(obj, f)

def load_linear(layer, path: str):
    obj = json.load(open(path, "r"))
    layer.W.data = list(obj["W"]["data"])
    layer.b.data = list(obj["b"]["data"])
