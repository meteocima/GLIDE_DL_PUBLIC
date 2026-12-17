"""StableAdamW: AdamW with per-tensor update clipping (Wortsman, Dettmers et al. 2023,
arXiv 2304.13013, Algorithm 2 and App. E.2; issue #49)."""

import torch

from src.era5land.optim import StableAdamW


def two_tensors():
    torch.manual_seed(0)
    return [
        torch.nn.Parameter(torch.randn(3, 4, dtype=torch.float64)),
        torch.nn.Parameter(torch.randn(5, dtype=torch.float64)),
    ]


def test_without_an_anomalous_gradient_it_steps_exactly_as_adamw():
    # every element's gradient shrinks step by step, so g_t² is below its own moving
    # average: RMS_t < 1 on every tensor and nothing is clipped
    ours, theirs = two_tensors(), two_tensors()
    kw = {"lr": 1e-3, "betas": (0.9, 0.99), "eps": 1e-8, "weight_decay": 1e-4}
    a, b = StableAdamW(ours, **kw), torch.optim.AdamW(theirs, **kw)
    gen = torch.Generator().manual_seed(1)
    base = [torch.randn(p.shape, generator=gen, dtype=torch.float64) * 1e-2 for p in ours]
    for k in range(20):
        for p, q, g0 in zip(ours, theirs, base):
            g = g0 * 0.95**k
            p.grad, q.grad = g.clone(), g.clone()
        a.step()
        b.step()
    for p, q in zip(ours, theirs):
        torch.testing.assert_close(p, q, rtol=1e-12, atol=1e-14)


def test_a_gradient_ten_times_its_history_is_stepped_at_the_rate_divided_by_rms():
    # Worked example from Algorithm 2 in the paper's own form (bias correction inside the
    # moving averages), computed apart: two steps at g = (0.01, 0.02) give RMS = 1 (no
    # clipping); the third, g = (0.1, 0.02), gives RMS_t = sqrt((0.1²/û₁ + 0.02²/û₂)/2)
    # = 1.398698782948, so η = 1e-3 / 1.398698782948
    # (docs/research/ens_fc_v3_divergence/stableadamw_worked_example.py).
    p = torch.nn.Parameter(torch.zeros(2, dtype=torch.float64))
    opt = StableAdamW([p], lr=1e-3, betas=(0.9, 0.99), eps=1e-8, weight_decay=0.0)
    for g in ([0.01, 0.02], [0.01, 0.02], [0.1, 0.02]):
        p.grad = torch.tensor(g, dtype=torch.float64)
        opt.step()
    expected = torch.tensor([-0.00252724297143999, -0.0027149488606795073], dtype=torch.float64)
    torch.testing.assert_close(p.detach(), expected, rtol=1e-10, atol=0)


def test_a_burst_on_one_tensor_leaves_a_calm_tensor_stepping_as_adamw():
    burst = torch.nn.Parameter(torch.zeros(2, dtype=torch.float64))
    calm, alone = (torch.nn.Parameter(torch.ones(3, dtype=torch.float64)) for _ in range(2))
    kw = {"lr": 1e-3, "betas": (0.9, 0.99), "eps": 1e-8, "weight_decay": 1e-4}
    ours, adamw = StableAdamW([burst, calm], **kw), torch.optim.AdamW([alone], **kw)
    for k, g in enumerate(([0.01, 0.02], [0.01, 0.02], [0.1, 0.02])):
        burst.grad = torch.tensor(g, dtype=torch.float64)
        calm.grad = torch.full((3,), 0.05 * 0.9**k, dtype=torch.float64)
        alone.grad = calm.grad.clone()
        ours.step()
        adamw.step()
    torch.testing.assert_close(calm, alone, rtol=1e-12, atol=1e-14)


def test_the_largest_rms_of_the_last_step_is_reported():
    # the worked example above: RMS = 1 on the first two steps, 1.398698782948 on the burst
    quiet = torch.nn.Parameter(torch.ones(3, dtype=torch.float64))
    p = torch.nn.Parameter(torch.zeros(2, dtype=torch.float64))
    opt = StableAdamW([quiet, p], lr=1e-3, betas=(0.9, 0.99), eps=1e-8, weight_decay=0.0)
    for k, g in enumerate(([0.01, 0.02], [0.01, 0.02], [0.1, 0.02])):
        quiet.grad = torch.full((3,), 0.05 * 0.9**k, dtype=torch.float64)
        p.grad = torch.tensor(g, dtype=torch.float64)
        opt.step()
        if k == 1:
            assert abs(opt.max_update_rms - 1.0) < 1e-12
    assert abs(opt.max_update_rms - 1.398698782948) < 1e-11


def test_a_sparse_gradient_is_refused_as_adamw_refuses_it():
    import pytest

    p = torch.nn.Parameter(torch.zeros(3))
    p.grad = torch.zeros(3).to_sparse()
    with pytest.raises(RuntimeError, match="sparse"):
        StableAdamW([p]).step()
