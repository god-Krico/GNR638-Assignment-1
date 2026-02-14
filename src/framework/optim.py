from .tensor import Tensor

class SGD:
    def __init__(self, params, lr: float):
        self.params = list(params)
        self.lr = lr

    def zero_grad(self):
        for p in self.params:
            p.zero_grad()

    def step(self):
        for p in self.params:
            if p.grad is None:
                continue
            p.data = [v - self.lr * g for v, g in zip(p.data, p.grad.data)]
