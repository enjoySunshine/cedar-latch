#!/usr/bin/env python3
"""Reproduce the no-clip baseline and exercise global grad-norm clipping."""
import sys
sys.path.insert(0, "/workspace")
from tinygrad import Tensor
from tinygrad.nn.optim import SGD
from tinygrad.helpers import Context

def build():
  W = Tensor([[3.0, 0.0], [0.0, 4.0]])
  x = Tensor([2.0, -2.0])
  s = Tensor([5.0])          # participates in loss, but is NOT handed to the optimizer
  return W, x, s

def loss_of(W, x, s):
  return (W * W).sum() + (x * x).sum() + (s * s).sum()

def grad_norm(ts):
  total = None
  for t in ts:
    sq = (t.grad * t.grad).sum()
    total = sq if total is None else total + sq
  return total.sqrt()

def run(clip=None):
  with Context(TRAINING=1, DEV="PYTHON"):
    W, x, s = build()
    opt = SGD([W, x], lr=0.1)
    opt.zero_grad()
    loss = loss_of(W, x, s)
    loss.backward()
    if clip is not None:
      from tinygrad.nn.optim import clip_grad_norm
      total = clip_grad_norm([W, x], clip).item()
    else:
      total = grad_norm([W, x]).item()
    s_grad_before = s.grad.reshape(()).item()
    opt.step()
    return W, x, s, total, s_grad_before

if __name__ == "__main__":
  W, x, s, total, sg = run(clip=None)
  print("no clip:")
  print("  W =", W.tolist())
  print("  x =", x.tolist())
  print("  total grad norm =", total)
  print("  s grad =", sg)

  if len(sys.argv) > 1 and sys.argv[1] == "clip":
    W, x, s, total, sg = run(clip=5.0)
    print("clip 5:")
    print("  W =", W.tolist())
    print("  x =", x.tolist())
    print("  total grad norm =", total)
    print("  s grad =", sg)
