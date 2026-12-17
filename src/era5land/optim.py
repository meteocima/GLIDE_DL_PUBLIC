"""StableAdamW: AdamW with per-tensor update clipping (issue #49).

Wortsman, Dettmers et al. 2023, "Stable and low-precision training for large-scale
vision-language models", arXiv 2304.13013, Algorithm 2 (§3.5) and App. E.2: each tensor's
learning rate is divided by max(1, RMS_t), RMS_t = sqrt(mean(g_t² / max(û_t, ε²))), û_t the
bias-corrected second moment including g_t. The paper writes the bias correction inside the
moving averages (footnote 2: equivalent); this module keeps torch.optim.AdamW's form so that,
when no tensor is clipped, it steps as AdamW (to rounding: RMS_t = 1 can come out
1 + 4e-16). Weight decay uses the clipped rate,
as in Algorithm 2's last line.

Why: the members of ens_fc_v1/v3 that diverged did so through nearly dormant tensors whose
Adam steps grew to 1-4 lr per element (docs/research/ens_fc_v3_divergence/README.md), the
"stuck-in-the-past" case of the paper's §3.4 (docs/research/adam_instability_literature.md).
"""

import math

import torch


class StableAdamW(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.99), eps=1e-8, weight_decay=1e-2):
        defaults = {"lr": lr, "betas": betas, "eps": eps, "weight_decay": weight_decay}
        super().__init__(params, defaults)
        self._rms = []

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        rms_seen = []
        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                if g.is_sparse:
                    raise RuntimeError("StableAdamW does not support sparse gradients")
                state = self.state[p]
                if not state:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p)
                    state["exp_avg_sq"] = torch.zeros_like(p)
                state["step"] += 1
                t = float(state["step"])  # a tensor in a state loaded from torch's AdamW
                m, v = state["exp_avg"], state["exp_avg_sq"]
                m.lerp_(g, 1 - beta1)
                v.mul_(beta2).addcmul_(g, g, value=1 - beta2)
                bc1, bc2 = 1 - beta1**t, 1 - beta2**t
                u_hat = (v / bc2).clamp_min(group["eps"] ** 2)
                rms = (g * g / u_hat).mean().sqrt()  # a tensor: no device sync per parameter
                rms_seen.append(rms)
                lr = group["lr"] / rms.clamp_min(1.0)
                p.mul_(1 - lr * group["weight_decay"])
                denom = (v.sqrt() / math.sqrt(bc2)).add_(group["eps"])
                p.sub_(m / denom * (lr / bc1))
        self._rms = rms_seen
        return loss

    @property
    def max_update_rms(self) -> torch.Tensor:
        """The largest RMS_t over the tensors of the last step, a 0-d float64 tensor on the
        parameters' device (≤ 1: nothing was clipped; NaN before any step). The paper's App. D
        finds it rising 1-8 steps before a loss spike."""
        if not self._rms:
            return torch.tensor(float("nan"), dtype=torch.float64)
        return torch.stack([r.double() for r in self._rms]).max()
