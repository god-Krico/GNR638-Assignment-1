from .parameter import Parameter
from .tensor import Tensor
from .ops import matvec, add
from .ops import conv2d
import random

class Linear:
    def __init__(self, in_dim: int, out_dim: int):
        # simple deterministic init for now (we'll improve later)
        w = [0.01] * (out_dim * in_dim)
        b = [0.0] * out_dim
        self.W = Parameter(w, [out_dim, in_dim])
        self.b = Parameter(b, [out_dim])

    def parameters(self):
        return [self.W, self.b]

    def __call__(self, x: Tensor) -> Tensor:
        y = matvec(self.W, x)
        y = add(y, self.b)
        return y


class Conv2D:
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int):
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size

        # Weight shape: [C_out, C_in, K, K]
        weight_size = out_channels * in_channels * kernel_size * kernel_size
        w = [random.uniform(-0.1, 0.1) for _ in range(weight_size)]
        b = [0.0] * out_channels

        self.W = Parameter(w, [out_channels, in_channels, kernel_size, kernel_size])
        self.b = Parameter(b, [out_channels])

    def parameters(self):
        return [self.W, self.b]

    def __call__(self, x: Tensor) -> Tensor:
        return conv2d(x, self.W, self.b)
