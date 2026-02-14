from .tensor import Tensor

class Parameter(Tensor):
    def __init__(self, data, shape):
        super().__init__(data=list(data), shape=list(shape), requires_grad=True)
