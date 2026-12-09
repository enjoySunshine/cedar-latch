import numpy as np
import torch
import unittest
from tinygrad import Tensor, Device, dtypes
from tinygrad.nn.optim import Adam, SGD, AdamW, Muon, LAMB, clip_grad_norm
from tinygrad.helpers import Context
from test.helpers import needs_devices

np.random.seed(1337)
x_init = np.random.randn(1,4).astype(np.float32)
W_init = np.random.randn(4,4).astype(np.float32)

def _param(tensor, val):
  return tensor(val, requires_grad=True) if tensor is torch.tensor else tensor(val)

class TeenyNet:
  def __init__(self, tensor):
    self.x = _param(tensor, x_init.copy())
    self.W = _param(tensor, W_init.copy())
  def forward(self):
    return (self.x * self.W).sum()

def step(tensor, optim, steps=1, **kwargs):
  net = TeenyNet(tensor)
  optim = optim([net.x, net.W], **kwargs)
  for _ in range(steps):
    out = net.forward()
    optim.zero_grad()
    out.backward()
    optim.step()
  return net.x.detach().numpy(), net.W.detach().numpy()

class TestOptim(unittest.TestCase):
  def setUp(self): self.enterContext(Context(TRAINING=1))

  def _test_optim(self, tinygrad_optim, torch_optim, steps, opts, atol, rtol):
    for x,y in zip(step(Tensor, tinygrad_optim, steps, **opts),
                   step(torch.tensor, torch_optim, steps, **opts)):
      np.testing.assert_allclose(x, y, atol=atol, rtol=rtol)

  def _test_sgd(self, steps, opts, atol, rtol): self._test_optim(SGD, torch.optim.SGD, steps, opts, atol, rtol)
  def _test_adam(self, steps, opts, atol, rtol): self._test_optim(Adam, torch.optim.Adam, steps, opts, atol, rtol)
  def _test_adamw(self, steps, opts, atol, rtol): self._test_optim(AdamW, torch.optim.AdamW, steps, opts, atol, rtol)
  def _test_muon(self, steps, opts, atol, rtol): self._test_optim(Muon, torch.optim.Muon, steps, opts, atol, rtol)

  def test_multistep_sgd_high_lr_momentum(self): self._test_sgd(2, {'lr': 10, 'momentum': 0.9}, 1e-5, 3e-4)
  def test_multistep_sgd_high_lr_nesterov_momentum_wd(self):
    self._test_sgd(2, {'lr': 9, 'momentum': 0.9, 'nesterov': True, 'weight_decay': 0.1}, 1e-5, 3e-4)

  def test_multistep_muon_high_lr_teeny(self): self._test_muon(2, {'lr': 1.1}, 1e-2, 5e-4)

  def test_multistep_adam_high_lr(self): self._test_adam(2, {'lr': 10}, 2e-3, 5e-4)

  def test_multistep_adamw_high_lr(self): self._test_adamw(2, {'lr': 10}, 5e-4, 2e-3)

  def test_duped_weights(self):
    losses = []
    for i in range(2):
      w = Tensor(x_init.copy())
      opt = SGD([w], lr=0.1) if i == 0 else SGD([w, w], lr=0.1)

      loss = None
      for _ in range(2):
        loss = w.sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
      losses.append(loss.numpy())

    np.testing.assert_allclose(losses[0], losses[1], atol=1e-4, rtol=0)

  @unittest.skipUnless(dtypes.half in Device[Device.DEFAULT].renderer.supported_dtypes(), "need half")
  def test_mixed_precision(self):
    self.enterContext(Context(DEFAULT_FLOAT=dtypes.half))
    # weight update would overflow without upcasting
    self._test_sgd(1, {'lr': 1e10}, 1e-6, 3e-4)

  def test_assert_tensor_train(self):
    t = Tensor.ones((1,1))
    optimizer = Adam([t])
    optimizer.zero_grad()
    t.sum().backward()
    with Context(TRAINING=0):
      self.assertRaises(RuntimeError, optimizer.step)
    with Context(TRAINING=1):
      optimizer.step()

  def test_lamb_cpu_offload(self):
    # test that LAMB works when optimizer params (m, v, b1_t, b2_t) are moved to CPU
    t = Tensor(x_init.copy())
    opt = LAMB([t])
    # move optimizer state to CPU
    for p in opt.m + opt.v + [opt.b1_t, opt.b2_t]: p.to_("CPU")
    # run a step
    t.sum().backward()
    opt.step()
    self.assertEqual(t.device, Device.DEFAULT)
    self.assertEqual(opt.m[0].device, "CPU")

  @needs_devices(2)
  def test_lamb_cpu_offload_multi(self):
    ds = tuple(f"{Device.DEFAULT}:{i}" for i in range(2))
    t = Tensor(x_init.copy()).shard(ds, axis=1)
    ds = t.device
    opt = LAMB([t])
    # move optimizer state to CPU
    for p in opt.m + opt.v + [opt.b1_t, opt.b2_t]: p.to_("CPU")
    # run a step
    t.sum().backward()
    opt.step()
    self.assertEqual(t.device, ds)
    self.assertEqual(opt.m[0].device, "CPU")

class TestClipGradNorm(unittest.TestCase):
  def setUp(self): self.enterContext(Context(TRAINING=1))

  def _build(self):
    # 2x2 weight [[3,0],[0,4]], length-2 vector [2,-2], and a standalone 5
    # that is in the loss but never given to the optimizer.
    W = Tensor([[3.0, 0.0], [0.0, 4.0]])
    x = Tensor([2.0, -2.0])
    s = Tensor([5.0])
    opt = SGD([W, x], lr=0.1)
    opt.zero_grad()
    ((W * W).sum() + (x * x).sum() + (s * s).sum()).backward()
    return W, x, s, opt

  def test_no_clip_path_unchanged(self):
    W, x, s, opt = self._build()
    np.testing.assert_allclose(Tensor.cat(W.grad.flatten(), x.grad.flatten()).square().sum().sqrt().item(),
                               11.489125, rtol=1e-6)
    np.testing.assert_allclose(s.grad.item(), 10.0)
    opt.step()
    np.testing.assert_allclose(W.numpy(), [[2.4, 0.0], [0.0, 3.2]], rtol=1e-6)
    np.testing.assert_allclose(x.numpy(), [1.6, -1.6], rtol=1e-6)
    np.testing.assert_allclose(s.numpy(), 5.0)  # never updated

  def test_clip_shrinks_global_norm_before_step(self):
    W, x, s, opt = self._build()
    total = clip_grad_norm([W, x], 5.0).item()
    # after backward + clip, before any weight move, the participating norm is 5
    np.testing.assert_allclose(total, 5.0, atol=1e-5)
    np.testing.assert_allclose(Tensor.cat(W.grad.flatten(), x.grad.flatten()).square().sum().sqrt().item(),
                               5.0, atol=1e-5)
    # the standalone 5 does not take part and is not rescaled
    np.testing.assert_allclose(s.grad.item(), 10.0)
    # zero cells stay exactly zero, negative entries keep their sign
    self.assertEqual(W.grad.numpy()[0, 1], 0.0)
    self.assertEqual(W.grad.numpy()[1, 0], 0.0)
    self.assertLess(x.grad.numpy()[1], 0.0)
    opt.step()
    np.testing.assert_allclose(W.numpy(), [[2.738883, 0.0], [0.0, 3.651845]], atol=1e-6)
    np.testing.assert_allclose(x.numpy(), [1.825922, -1.825922], atol=1e-6)

  def test_clipping_twice_is_idempotent(self):
    W, x, s, opt = self._build()
    clip_grad_norm([W, x], 5.0)
    wg, xg = W.grad.numpy().copy(), x.grad.numpy().copy()
    total = clip_grad_norm([W, x], 5.0).item()
    np.testing.assert_allclose(total, 5.0, atol=1e-5)
    np.testing.assert_allclose(W.grad.numpy(), wg)
    np.testing.assert_allclose(x.grad.numpy(), xg)

  def test_loose_cap_is_noop(self):
    W, x, s, opt = self._build()
    wg, xg = W.grad.numpy().copy(), x.grad.numpy().copy()
    total = clip_grad_norm([W, x], 100.0).item()
    np.testing.assert_allclose(total, 11.489125, rtol=1e-6)
    np.testing.assert_allclose(W.grad.numpy(), wg)
    np.testing.assert_allclose(x.grad.numpy(), xg)

  def test_matches_torch_clip_grad_norm(self):
    W = Tensor([[3.0, 0.0], [0.0, 4.0]])
    x = Tensor([2.0, -2.0])
    ((W * W).sum() + (x * x).sum()).backward()
    tW = torch.tensor([[3.0, 0.0], [0.0, 4.0]], requires_grad=True)
    tx = torch.tensor([2.0, -2.0], requires_grad=True)
    (tW.square().sum() + tx.square().sum()).backward()
    torch.nn.utils.clip_grad_norm_([tW, tx], 5.0)
    total = clip_grad_norm([W, x], 5.0)
    np.testing.assert_allclose(total.item(), 5.0, atol=1e-5)  # post-clip norm
    wg: Tensor|None = W.grad
    xg: Tensor|None = x.grad
    assert wg is not None
    assert xg is not None
    np.testing.assert_allclose(wg.numpy(), tW.grad.numpy(), atol=1e-6)  # type: ignore[union-attr]
    np.testing.assert_allclose(xg.numpy(), tx.grad.numpy(), atol=1e-6)  # type: ignore[union-attr]

if __name__ == '__main__':
  unittest.main()
