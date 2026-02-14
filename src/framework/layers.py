from .parameter import Parameter
from .tensor import Tensor
from .ops import matvec, add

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
