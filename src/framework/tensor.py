from dataclasses import dataclass
from typing import List, Optional
from typing import Callable, Set


@dataclass
class Tensor:
    data: List[float]
    shape: List[int]
    requires_grad: bool = False
    grad: Optional["Tensor"] = None
    _prev: Set["Tensor"] = None
    _backward: Callable[[], None] = None


    def numel(self) -> int:
        n = 1
        for d in self.shape:
            n *= d
        return n

    def __post_init__(self):
        if self.numel() != len(self.data):
            raise ValueError(f"data length {len(self.data)} != numel {self.numel()} for shape {self.shape}")

    def backward(self):
        if self.grad is None:
            self.grad = Tensor([1.0], [1])

        topo = []
        visited = set()

        def build(v):
            vid = id(v)
            if vid in visited:
                return
            visited.add(vid)

            if v._prev:
                for child in v._prev:
                    build(child)
            topo.append(v)

        build(self)

        for v in reversed(topo):
            if v._backward:
                v._backward()

    def zero_grad(self):
        self.grad = None
