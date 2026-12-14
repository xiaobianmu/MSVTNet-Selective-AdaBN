"""Selective BN updates and probability pooling for a frozen MSVTNet.

All inference functions take signal tensors only. A trial is [1, 1, D, 1000].
Use one decoder per stream. Call reset() at every recording-session boundary.
"""
from contextlib import contextmanager

import torch
from torch import nn


DEPTHS = {"frozen": (), "l1": (1,), "l2": (3,), "l12": (1, 3),
          "l3": (8,), "all": (1, 3, 8)}


def selected_layers(net, depth):
    """Select the same depth(s) in K15, K31, K63 and K125."""
    table = {name: m for name, m in net.named_modules()
             if name.startswith("mstsconv.") and isinstance(m, nn.BatchNorm2d)}
    expected = [f"mstsconv.{b}.0.{i}" for b in range(4) for i in DEPTHS["all"]]
    if list(table) != expected:
        raise ValueError("Expected four MSVTNet branches with three BN layers each")
    return [table[f"mstsconv.{b}.0.{i}"] for b in range(4) for i in DEPTHS[depth]]


def pool(outputs):
    """Eqs. (1) and (7). Return main and pooled probabilities, each [batch, C]."""
    main, aux = outputs
    if len(aux) != 4:
        raise ValueError("Five-head pooling requires four auxiliary heads")
    p = torch.stack((main, *aux), dim=1).double().softmax(dim=-1)
    return p[:, 0], p.mean(dim=1)


class _Moments:
    """Independent source, target and mixed BN statistics for one layer."""

    def __init__(self, layer):
        self.layer = layer
        self.src_mu = layer.running_mean.double().clone()
        self.src_var = layer.running_var.double().clone()
        self.mu = torch.zeros_like(self.src_mu)
        self.var = torch.zeros_like(self.src_var)

    def reset(self):
        self.mu.zero_()
        self.var.zero_()
        self.layer.running_mean.copy_(self.src_mu)
        self.layer.running_var.copy_(self.src_var)

    def update(self, x, weight, mass):
        # Eqs. (3)-(4). Every trial contributes the same number of activations.
        v, m = torch.var_mean(x.double(), dim=(0, 2, 3), unbiased=False)
        self.var.add_((v - self.var) * weight + (1.0 - weight) * weight * (m - self.mu).square())
        self.mu.add_((m - self.mu) * weight)
        # Eq. (5). The source prior enters the mixture once, never the accumulator.
        delta = self.mu - self.src_mu
        self.layer.running_mean.copy_(self.src_mu + mass * delta)
        self.layer.running_var.copy_(
            (1.0 - mass) * self.src_var + mass * self.var + (1.0 - mass) * mass * delta.square()
        )


class OnlineAdaBN:
    """Process one completed trial at a time. The source is the initial checkpoint."""

    def __init__(self, net, depth="l3", prior=16, cuda_graph=False):
        if prior not in (16, 64):
            raise ValueError("Use one of the two evaluated source priors: 16 or 64")
        self.net = net.eval().requires_grad_(False)
        device = next(net.parameters()).device
        self.shape = (1, 1, net.nCh, net.nTime)
        self.t = torch.zeros((), dtype=torch.float64, device=device)
        self.prior = torch.full_like(self.t, prior)
        self.stats = [_Moments(m) for m in selected_layers(net, depth)]
        self.graph = None
        if cuda_graph:
            if device.type != "cuda":
                raise ValueError("CUDA graph replay requires a CUDA model")
            self._capture()

    @torch.inference_mode()
    def reset(self):
        self.t.zero_()
        for state in self.stats:
            state.reset()

    def _forward(self, trial):
        self.t.add_(1.0)
        weight = self.t.reciprocal()
        mass = self.t / (self.t + self.prior)
        handles = []
        try:
            for state in self.stats:
                # Pre-hooks update the selected layer before it normalizes this trial.
                def hook(layer, args, stats=state):
                    stats.update(args[0], weight, mass)
                handles.append(state.layer.register_forward_pre_hook(hook))
            return self.net(trial)
        finally:
            for handle in handles:
                handle.remove()

    @torch.inference_mode()
    def _capture(self):
        """Capture the same update and forward pass on fixed CUDA storage."""
        device = self.t.device
        self.input = torch.zeros(self.shape, device=device, dtype=torch.float32)
        current = torch.cuda.current_stream(device)
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(current)
        try:
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self._forward(self.input)
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph, stream=stream):
                    self.output = self._forward(self.input)
        finally:
            current.wait_stream(stream)
            self.reset()  # No warm-up observation contributes to the session.

    @torch.inference_mode()
    def step(self, trial):
        """Return the main and five-head probabilities for the current trial."""
        if trial.shape != self.shape or trial.device != self.t.device or trial.dtype != torch.float32:
            raise ValueError(f"Expected a float32 trial of shape {self.shape} on {self.t.device}")
        if self.graph is None:
            return pool(self._forward(trial))
        self.input.copy_(trial)
        self.graph.replay()
        return pool(self.output)


@contextmanager
def frozen_state(net, depth):
    """Restore selected buffers and check every other tensor bit for bit."""
    layers = selected_layers(net, depth)
    allowed = {id(t) for m in layers for t in (m.running_mean, m.running_var)}
    tensors = list(net.named_parameters()) + list(net.named_buffers())
    before = {key: t.detach().clone() for key, t in tensors}
    try:
        yield
    finally:
        with torch.no_grad():
            for key, t in tensors:
                if id(t) in allowed:
                    t.copy_(before[key])
                elif not torch.equal(t, before[key]):
                    raise RuntimeError(f"Frozen model state changed: {key}")


@torch.inference_mode()
def offline_session(net, x, depth):
    """Offline depth ablation only. The entire unlabeled session is available."""
    net.eval().requires_grad_(False)
    layers = selected_layers(net, depth)

    def replace_moments(layer, args):
        var, mean = torch.var_mean(args[0], dim=(0, 2, 3), unbiased=False)
        layer.running_mean.copy_(mean)
        layer.running_var.copy_(var)

    with frozen_state(net, depth):
        handles = [m.register_forward_pre_hook(replace_moments) for m in layers]
        try:
            return pool(net(x))
        finally:
            for handle in handles:
                handle.remove()
