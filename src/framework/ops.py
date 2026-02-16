from .tensor import Tensor
import math 
from .backend import load_backend
_backend = load_backend()


def add(a: Tensor, b: Tensor) -> Tensor:
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch: {a.shape} vs {b.shape}")

    out = Tensor(
        [x + y for x, y in zip(a.data, b.data)],
        list(a.shape),
        requires_grad=(a.requires_grad or b.requires_grad),
    )

    if out.requires_grad:
        out._prev = [a, b]

        def _backward():
            # d(out)/d(a) = 1, d(out)/d(b) = 1
            if a.requires_grad:
                if a.grad is None:
                    a.grad = Tensor([0.0] * len(a.data), list(a.shape))
                a.grad.data = [ga + go for ga, go in zip(a.grad.data, out.grad.data)]

            if b.requires_grad:
                if b.grad is None:
                    b.grad = Tensor([0.0] * len(b.data), list(b.shape))
                b.grad.data = [gb + go for gb, go in zip(b.grad.data, out.grad.data)]

        out._backward = _backward

    return out


def mul(a: Tensor, b: Tensor) -> Tensor:
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch: {a.shape} vs {b.shape}")

    out = Tensor(
        [x * y for x, y in zip(a.data, b.data)],
        list(a.shape),
        requires_grad=(a.requires_grad or b.requires_grad),
    )

    if out.requires_grad:
        out._prev = [a, b]

        def _backward():
            # out = a*b
            # d(out)/d(a) = b, d(out)/d(b) = a  (elementwise)
            if a.requires_grad:
                if a.grad is None:
                    a.grad = Tensor([0.0] * len(a.data), list(a.shape))
                a.grad.data = [ga + go * y for ga, go, y in zip(a.grad.data, out.grad.data, b.data)]

            if b.requires_grad:
                if b.grad is None:
                    b.grad = Tensor([0.0] * len(b.data), list(b.shape))
                b.grad.data = [gb + go * x for gb, go, x in zip(b.grad.data, out.grad.data, a.data)]

        out._backward = _backward

    return out

def matvec(W: Tensor, x: Tensor) -> Tensor:
    # W: [out, in], x: [in] -> y: [out]
    if len(W.shape) != 2 or len(x.shape) != 1:
        raise ValueError(f"Expected W[2D], x[1D], got W{W.shape}, x{x.shape}")
    out_dim, in_dim = W.shape
    if x.shape[0] != in_dim:
        raise ValueError(f"Shape mismatch: W{W.shape} cannot multiply x{x.shape}")

    y = []
    for o in range(out_dim):
        s = 0.0
        row_start = o * in_dim
        for i in range(in_dim):
            s += W.data[row_start + i] * x.data[i]
        y.append(s)

    out = Tensor(y, [out_dim], requires_grad=(W.requires_grad or x.requires_grad))

    if out.requires_grad:
        out._prev = [W, x]

        def _backward():
            # out[o] = sum_i W[o,i] * x[i]
            # dL/dW[o,i] += dL/dout[o] * x[i]
            # dL/dx[i]   += sum_o dL/dout[o] * W[o,i]
            if out.grad is None:
                raise RuntimeError("out.grad must be set before backward() for non-scalar output")

            if W.requires_grad and W.grad is None:
                W.grad = Tensor([0.0] * len(W.data), list(W.shape))
            if x.requires_grad and x.grad is None:
                x.grad = Tensor([0.0] * len(x.data), list(x.shape))

            # Grad for W
            if W.requires_grad:
                for o in range(out_dim):
                    go = out.grad.data[o]
                    row_start = o * in_dim
                    for i in range(in_dim):
                        W.grad.data[row_start + i] += go * x.data[i]

            # Grad for x
            if x.requires_grad:
                for i in range(in_dim):
                    s = 0.0
                    for o in range(out_dim):
                        go = out.grad.data[o]
                        s += go * W.data[o * in_dim + i]
                    x.grad.data[i] += s

        out._backward = _backward

    return out



def sum_all(a: Tensor) -> Tensor:
    out = Tensor([float(sum(a.data))], [1], requires_grad=a.requires_grad)

    if out.requires_grad:
        out._prev = [a]

        def _backward():
            if a.grad is None:
                a.grad = Tensor([0.0] * len(a.data), list(a.shape))
            # d(sum)/d(a_i) = 1 for every element
            a.grad.data = [ga + out.grad.data[0] for ga in a.grad.data]

        out._backward = _backward

    return out

def relu(a: Tensor) -> Tensor:
    out = Tensor([x if x > 0 else 0.0 for x in a.data], list(a.shape), requires_grad=a.requires_grad)

    if out.requires_grad:
        out._prev = [a]

        def _backward():
            if a.grad is None:
                a.grad = Tensor([0.0] * len(a.data), list(a.shape))
            for i, x in enumerate(a.data):
                a.grad.data[i] += out.grad.data[i] * (1.0 if x > 0 else 0.0)

        out._backward = _backward

    return out


def softmax(logits: Tensor) -> Tensor:
    if len(logits.shape) != 1:
        raise ValueError(f"softmax expects 1D tensor, got shape {logits.shape}")

    m = max(logits.data)
    exps = [math.exp(x - m) for x in logits.data]
    s = sum(exps)
    probs = [e / s for e in exps]
    return Tensor(probs, list(logits.shape), requires_grad=logits.requires_grad)


def nll_loss(probs: Tensor, target_index: int, eps: float = 1e-12) -> Tensor:
    if len(probs.shape) != 1:
        raise ValueError(f"nll_loss expects 1D probs, got shape {probs.shape}")
    if not (0 <= target_index < len(probs.data)):
        raise ValueError("target_index out of range")

    p = probs.data[target_index]
    if p < eps:
        p = eps
    import math
    return Tensor([-math.log(p)], [1], requires_grad=probs.requires_grad)


def softmax_cross_entropy_with_logits(logits: Tensor, target_index: int) -> Tensor:
    if len(logits.shape) != 1:
        raise ValueError(f"Expected 1D logits, got {logits.shape}")
    if not (0 <= target_index < len(logits.data)):
        raise ValueError("target_index out of range")

    m = max(logits.data)
    exps = [math.exp(x - m) for x in logits.data]
    s = sum(exps)
    probs = [e / s for e in exps]

    loss_value = -math.log(max(probs[target_index], 1e-12))
    out = Tensor([loss_value], [1], requires_grad=logits.requires_grad)

    if out.requires_grad:
        out._prev = [logits]

        def _backward():
            if logits.grad is None:
                logits.grad = Tensor([0.0] * len(logits.data), list(logits.shape))

            # dL/dlogits = probs; subtract 1 at target class
            # and multiply by upstream grad (out.grad is scalar [1])
            g = out.grad.data[0]
            for i in range(len(logits.data)):
                logits.grad.data[i] += g * probs[i]
            logits.grad.data[target_index] += g * (-1.0)

        out._backward = _backward

    return out
def conv2d(input: Tensor, weight: Tensor, bias: Tensor) -> Tensor:
    out_data = _backend.conv2d_forward(
        input.data,
        input.shape,
        weight.data,
        weight.shape,
        bias.data
    )

    C_out = weight.shape[0]
    H = input.shape[1]
    W = input.shape[2]
    K = weight.shape[2]

    H_out = H - K + 1
    W_out = W - K + 1

    out = Tensor(out_data, [C_out, H_out, W_out],
                 requires_grad=(input.requires_grad or weight.requires_grad or bias.requires_grad))

    if out.requires_grad:
        out._prev = [input, weight, bias]

        def _backward():
            d_input, d_weight, d_bias = _backend.conv2d_backward(
                input.data,
                input.shape,
                weight.data,
                weight.shape,
                out.grad.data
            )

            if input.requires_grad:
                if input.grad is None:
                    input.grad = Tensor([0.0] * len(input.data), list(input.shape))
                input.grad.data = [a + b for a, b in zip(input.grad.data, d_input)]

            if weight.requires_grad:
                if weight.grad is None:
                    weight.grad = Tensor([0.0] * len(weight.data), list(weight.shape))
                weight.grad.data = [a + b for a, b in zip(weight.grad.data, d_weight)]

            if bias.requires_grad:
                if bias.grad is None:
                    bias.grad = Tensor([0.0] * len(bias.data), list(bias.shape))
                bias.grad.data = [a + b for a, b in zip(bias.grad.data, d_bias)]

        out._backward = _backward

    return out

    
def maxpool2x2(input: Tensor) -> Tensor:
    C, H, W = input.shape
    H_out = H // 2
    W_out = W // 2

    out_data = []
    max_indices = []

    for c in range(C):
        for h in range(0, H, 2):
            for w in range(0, W, 2):
                region = []
                indices = []
                for dh in range(2):
                    for dw in range(2):
                        idx = c * H * W + (h + dh) * W + (w + dw)
                        region.append(input.data[idx])
                        indices.append(idx)

                max_val = max(region)
                max_idx = indices[region.index(max_val)]
                out_data.append(max_val)
                max_indices.append(max_idx)

    out = Tensor(out_data, [C, H_out, W_out], requires_grad=input.requires_grad)

    if out.requires_grad:
        out._prev = [input]

        def _backward():
            if input.grad is None:
                input.grad = Tensor([0.0] * len(input.data), list(input.shape))

            for i, idx in enumerate(max_indices):
                input.grad.data[idx] += out.grad.data[i]

        out._backward = _backward

    return out
