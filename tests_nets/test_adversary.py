import numpy as np
import torch

from pcg_edge.models.adversary import SourceAdversary, dann_schedule, grad_reverse
from pcg_edge.models.tcn import PCGTCN, TCNConfig
from pcg_edge.training.trainer import TrainConfig, train_model


def test_grad_reverse_flips_and_scales_gradient():
    x = torch.ones(3, requires_grad=True)
    grad_reverse(x, 0.5).sum().backward()
    assert torch.allclose(x.grad, torch.full((3,), -0.5))


def test_dann_schedule_ramps_from_zero_to_one():
    assert dann_schedule(0.0) == 0.0
    assert 0.99 < dann_schedule(1.0) <= 1.0


def test_adversary_output_shape_and_label_conditioning():
    adv = SourceAdversary(32, 5)
    emb = torch.randn(4, 32)
    out0 = adv(emb, torch.zeros(4), 1.0)
    out1 = adv(emb, torch.ones(4), 1.0)
    assert out0.shape == (4, 5)
    assert not torch.allclose(out0, out1)


def test_adversarial_training_keeps_tcn_state_dict_and_stream_equivalence():
    rng = np.random.default_rng(0)
    sig = [rng.standard_normal(6000).astype(np.float32) for _ in range(16)]
    y = np.array([0, 1] * 8)
    src = np.array(["a", "b", "c", "d"] * 4)
    cfg = TCNConfig()
    tcfg = TrainConfig(max_epochs=1, batch_size=8, device="cpu")
    model, hist = train_model(cfg, tcfg, sig, y, sig[:8], y[:8], 0, tr_src=src, adv_lambda=0.3)
    assert set(model.state_dict()) == set(PCGTCN(cfg).state_dict())
    assert not np.isnan(hist["adv_loss"]).all()
    x = torch.from_numpy(sig[0][:4800])[None, None]
    offline = model(x)
    state = {}
    for i in range(0, 4800, 480):
        streamed = model.stream(x[..., i:i + 480], state)
    assert torch.allclose(offline, streamed, atol=1e-5)


def test_default_training_path_is_unchanged_by_new_options():
    rng = np.random.default_rng(1)
    sig = [rng.standard_normal(6000).astype(np.float32) for _ in range(16)]
    y = np.array([0, 1] * 8)
    cfg = TCNConfig()
    tcfg = TrainConfig(max_epochs=1, batch_size=8, device="cpu")
    m1, _ = train_model(cfg, tcfg, sig, y, sig[:8], y[:8], 3)
    m2, _ = train_model(cfg, tcfg, sig, y, sig[:8], y[:8], 3, tr_src=np.array(["a"] * 16), adv_lambda=0.0)
    for k, v in m1.state_dict().items():
        assert torch.equal(v, m2.state_dict()[k])
