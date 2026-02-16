# import json

# def save_linear(layer, path: str):
#     obj = {
#         "meta": {
#             "layer_type": "Linear",
#             "in_dim": layer.W.shape[1],
#             "out_dim": layer.W.shape[0]
#         },
#         "W": {"data": layer.W.data, "shape": layer.W.shape},
#         "b": {"data": layer.b.data, "shape": layer.b.shape},
#     }

#     with open(path, "w") as f:
#         json.dump(obj, f)

# def load_linear(layer, path: str):
#     obj = json.load(open(path, "r"))
#     layer.W.data = list(obj["W"]["data"])
#     layer.b.data = list(obj["b"]["data"])


import json

def save_cnn(model, path: str):
    obj = {
        "meta": {
            "model_type": "SimpleCNN"
        },
        "conv_W": {"data": model.conv.W.data, "shape": model.conv.W.shape},
        "conv_b": {"data": model.conv.b.data, "shape": model.conv.b.shape},
        "fc_W": {"data": model.fc.W.data, "shape": model.fc.W.shape},
        "fc_b": {"data": model.fc.b.data, "shape": model.fc.b.shape},
    }

    with open(path, "w") as f:
        json.dump(obj, f)


def load_cnn(model, path: str):
    obj = json.load(open(path, "r"))

    model.conv.W.data = list(obj["conv_W"]["data"])
    model.conv.b.data = list(obj["conv_b"]["data"])
    model.fc.W.data = list(obj["fc_W"]["data"])
    model.fc.b.data = list(obj["fc_b"]["data"])
