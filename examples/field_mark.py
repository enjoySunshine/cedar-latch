import numpy as np
from tinygrad import Tensor
from tinygrad.helpers import Context
from tinygrad.nn.optim import SGD


def run(cap):
    w = Tensor([[3.0, 0.0], [0.0, 4.0]])
    b = Tensor([2.0, -2.0])
    extra = Tensor([5.0])
    kw = {} if cap is None else {"max_norm": cap}
    opt = SGD([w, b], lr=0.1, momentum=0.0, **kw)
    with Context(TRAINING=1):
        ((w * w).sum() + (b * b).sum() + (extra * extra).sum()).backward()
        gw = w.grad.numpy().reshape(-1)
        gb = b.grad.numpy().reshape(-1)
        ge = float(extra.grad.numpy().reshape(-1)[0])
        norm = float(np.sqrt((gw ** 2).sum() + (gb ** 2).sum()))
        print(f"norm {norm:.6f} extra {ge:.6f} gw0 {gw[0]:.6f}")
        opt.step()
    print(f"w0 {float(w.numpy().reshape(-1)[0]):.6f} b0 {float(b.numpy().reshape(-1)[0]):.6f}")


if __name__ == "__main__":
    print("== open")
    try:
        run(None)
    except Exception as e:
        line = str(e).splitlines()
        print(type(e).__name__, (line[0] if line else "")[:160])
    print("== cap")
    try:
        run(5.0)
    except Exception as e:
        line = str(e).splitlines()
        print(type(e).__name__, (line[0] if line else "")[:160])
