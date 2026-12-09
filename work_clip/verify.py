#!/usr/bin/env python3
"""Verify every requirement from the clipping spec."""
import sys, math
sys.path.insert(0, "/workspace")
from tinygrad import Tensor
from tinygrad.nn.optim import SGD, clip_grad_norm
from tinygrad.helpers import Context

def build():
  W = Tensor([[3.0, 0.0], [0.0, 4.0]])
  x = Tensor([2.0, -2.0])
  s = Tensor([5.0])          # in the loss, not in the optimizer
  return W, x, s

def loss_of(W, x, s): return (W * W).sum() + (x * x).sum() + (s * s).sum()

def norm_of(ts):
  total = None
  for t in ts:
    sq = (t.grad * t.grad).sum()
    total = sq if total is None else total + sq
  return total.sqrt().item()

failures = []
def check(name, got, want, tol=1e-5):
  if isinstance(got, list):
    flat_got, flat_want = [], []
    def flat(v, out):
      for e in v: flat(e, out) if isinstance(e, list) else out.append(e)
    flat(got, flat_got); flat(want, flat_want)
    ok = all(abs(a - b) <= tol for a, b in zip(flat_got, flat_want)) and len(flat_got) == len(flat_want)
  else: ok = abs(got - want) <= tol
  print(f"{'ok ' if ok else 'FAIL'} {name}: got={got} want={want}")
  if not ok: failures.append(name)

with Context(TRAINING=1, DEV="PYTHON"):
  # ---------- no-clip path stays exactly as before ----------
  W, x, s = build()
  opt = SGD([W, x], lr=0.1)
  opt.zero_grad()
  loss_of(W, x, s).backward()
  check("no-clip total grad norm", norm_of([W, x]), 11.489125, tol=1e-6)
  check("no-clip s grad", s.grad.reshape(()).item(), 10.0)
  opt.step()
  check("no-clip W00", W.tolist()[0][0], 2.4)
  check("no-clip W11", W.tolist()[1][1], 3.2)
  check("no-clip W01 stays 0", W.tolist()[0][1], 0.0)
  check("no-clip W10 stays 0", W.tolist()[1][0], 0.0)
  check("no-clip x0", x.tolist()[0], 1.6)
  check("no-clip x1 keeps minus sign", x.tolist()[1], -1.6)

  # ---------- clipped path ----------
  W, x, s = build()
  opt = SGD([W, x], lr=0.1)
  opt.zero_grad()
  loss_of(W, x, s).backward()

  returned = clip_grad_norm([W, x], 5.0).item()
  # right after backward+clip, before any weight move:
  check("clip returns post-clip norm", returned, 5.0, tol=1e-5)
  check("post-clip measured norm", norm_of([W, x]), 5.0, tol=1e-5)
  measured = norm_of([W, x])
  if measured < 11.0: print(f"ok  post-clip norm moved off 11.489: {measured}")
  else:
    print(f"FAIL post-clip norm still near old value: {measured}")
    failures.append("post-clip norm moved off 11.489")
  check("s grad untouched by clip", s.grad.reshape(()).item(), 10.0)
  check("zero W01 grad still 0", W.grad.tolist()[0][1], 0.0)
  check("zero W10 grad still 0", W.grad.tolist()[1][0], 0.0)
  check("x1 grad keeps minus sign", x.grad.tolist()[1], -1.740777, tol=1e-5)

  opt.step()
  check("clip W00", W.tolist()[0][0], 2.738883, tol=1e-6)
  check("clip W11", W.tolist()[1][1], 3.651845, tol=1e-6)
  check("clip W01 stays 0", W.tolist()[0][1], 0.0)
  check("clip W10 stays 0", W.tolist()[1][0], 0.0)
  check("clip x0", x.tolist()[0], 1.825922, tol=1e-6)
  check("clip x1 keeps minus sign", x.tolist()[1], -1.825922, tol=1e-6)
  check("s value never updated", s.item(), 5.0)

  # ---------- clipping again on already-clipped grads must be a no-op ----------
  W, x, s = build()
  opt = SGD([W, x], lr=0.1)
  opt.zero_grad()
  loss_of(W, x, s).backward()
  clip_grad_norm([W, x], 5.0)
  g_before = (W.grad.tolist(), x.grad.tolist())
  second = clip_grad_norm([W, x], 5.0).item()
  check("second clip is idempotent (norm)", second, 5.0, tol=1e-5)
  check("second clip leaves W grad", W.grad.tolist(), g_before[0])
  check("second clip leaves x grad", x.grad.tolist(), g_before[1])

  # ---------- max_norm larger than actual norm: nothing changes ----------
  W, x, s = build()
  opt = SGD([W, x], lr=0.1)
  opt.zero_grad()
  loss_of(W, x, s).backward()
  before = (W.grad.tolist(), x.grad.tolist())
  n = clip_grad_norm([W, x], 100.0).item()
  check("loose cap keeps norm", n, 11.489125, tol=1e-5)
  check("loose cap keeps W grad", W.grad.tolist(), before[0])
  check("loose cap keeps x grad", x.grad.tolist(), before[1])

print()
print("ALL PASS" if not failures else f"FAILURES: {failures}")
sys.exit(1 if failures else 0)
