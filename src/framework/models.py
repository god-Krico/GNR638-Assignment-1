# # from .layers import Conv2D, Linear
# # from .ops import relu, maxpool2x2
# # from .tensor import Tensor

# # class SimpleCNN:
# #     def __init__(self, in_channels: int, num_classes: int):
# #         self.conv = Conv2D(in_channels, 8, 3)

# #         # After conv: 30x30
# #         # After pool: 15x15
# #         self.fc = Linear(8 * 15 * 15, num_classes)

# #     def parameters(self):
# #         return self.conv.parameters() + self.fc.parameters()

# #     def __call__(self, x: Tensor) -> Tensor:
# #         x = self.conv(x)
# #         x = relu(x)
# #         x = maxpool2x2(x)
# #         x = Tensor(x.data, [8 * 15 * 15], requires_grad=x.requires_grad)
# #         x = self.fc(x)
# #         return x


from .layers import Linear
from .tensor import Tensor
from .ops import relu, maxpool2x2
from .parameter import Parameter
from .backend import load_backend


class SimpleCNN:
    def __init__(self, in_channels: int, num_classes: int):
        backend = load_backend()

        # ---- Conv1: in_channels → 8 filters ----
        self.conv1_W = Parameter(
            [0.01] * (8 * in_channels * 3 * 3),
            [8, in_channels, 3, 3]
        )
        self.conv1_b = Parameter([0.0] * 8, [8])

        # ---- Conv2: 8 → 16 filters ----
        self.conv2_W = Parameter(
            [0.01] * (16 * 8 * 3 * 3),
            [16, 8, 3, 3]
        )
        self.conv2_b = Parameter([0.0] * 16, [16])

        # After Conv1 (32 → 30)
        # After Conv2 (30 → 28)
        # After Pool (28 → 14)
        # Final size = 16 × 14 × 14
        self.fc = Linear(16 * 14 * 14, num_classes)

        self.backend = backend

    def parameters(self):
        return [
            self.conv1_W, self.conv1_b,
            self.conv2_W, self.conv2_b,
            *self.fc.parameters()
        ]

    # def __call__(self, x: Tensor) -> Tensor:
    #     # ---- Conv1 ----
    #     x = self.backend.conv2d_forward(x, self.conv1_W, self.conv1_b)
    #     x = relu(x)

    #     # ---- Conv2 ----
    #     x = self.backend.conv2d_forward(x, self.conv2_W, self.conv2_b)
    #     x = relu(x)

    #     # ---- Pool ----
    #     x = maxpool2x2(x)

    #     # ---- Flatten ----
    #     x = Tensor(x.data, [len(x.data)], requires_grad=x.requires_grad)

    #     # ---- FC ----
    #     x = self.fc(x)

    #     return x

    def __call__(self, x: Tensor) -> Tensor:

    # ---- Conv1 ----
        out_data = self.backend.conv2d_forward(
            x.data,
            x.shape,
            self.conv1_W.data,
            self.conv1_W.shape,
            self.conv1_b.data
        )

        # Output shape after Conv1: [8, 30, 30]
        x = Tensor(out_data, [8, 30, 30], requires_grad=True)
        x = relu(x)

        # ---- Conv2 ----
        out_data = self.backend.conv2d_forward(
            x.data,
            x.shape,
            self.conv2_W.data,
            self.conv2_W.shape,
            self.conv2_b.data
        )

        # Output shape after Conv2: [16, 28, 28]
        x = Tensor(out_data, [16, 28, 28], requires_grad=True)
        x = relu(x)

        # ---- Pool ----
        x = maxpool2x2(x)

        # ---- Flatten ----
        x = Tensor(x.data, [len(x.data)], requires_grad=x.requires_grad)

        # ---- FC ----
        x = self.fc(x)

        return x



