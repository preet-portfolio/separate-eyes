import pytest
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.flop_counter import FlopCounterMode

from mini.model import DESIGNS, Config, Model, train_flops

SMALL = dict(d=64, layers=4, head=16, vocab=40)


def build(design, seed=0, **kw):
    torch.manual_seed(seed)
    return Model(Config(design=design, **{**SMALL, **kw})).eval()


def inputs(n=2):
    g = torch.Generator().manual_seed(0)
    return (torch.randint(0, 256, (n, 64, 64, 3), dtype=torch.uint8, generator=g),
            torch.randint(2, 40, (n, 12), generator=g))


def wake(model):
    """Give zero-initialised vision modules non-zero weights, as training would."""
    with torch.no_grad():
        for p in model.vision_only_parameters():
            p.add_(0.3 * torch.randn_like(p))
    return model


@pytest.mark.parametrize("design", DESIGNS)
def test_returns_one_prediction_per_text_token(design):
    img, tok = inputs()
    m = build(design)
    assert m(tok, img).shape == (2, 12, 40)
    assert m(tok).shape == (2, 12, 40)


@pytest.mark.parametrize("design", DESIGNS)
def test_text_cannot_see_later_text(design):
    img, tok = inputs()
    m = wake(build(design))
    changed = tok.clone()
    changed[:, 7] = (changed[:, 7] + 1) % 40
    for image in (img, None):
        a, b = m(tok, image), m(changed, image)
        assert torch.allclose(a[:, :7], b[:, :7], atol=1e-5)
        assert not torch.allclose(a[:, 7:], b[:, 7:], atol=1e-3)


@pytest.mark.parametrize("design", DESIGNS)
def test_every_design_lets_the_image_influence_the_text(design):
    img, tok = inputs()
    m = wake(build(design))
    assert not torch.allclose(m(tok, img), m(tok, 255 - img), atol=1e-3)


@pytest.mark.parametrize("design", ["encoder_free", "in_fusion"])
def test_vision_tokens_attend_to_later_vision_tokens_but_not_to_text(design):
    img, tok = inputs(1)
    m = build(design)
    states = []
    m.blocks[0].register_forward_hook(lambda mod, a, out: states.append(out))
    m(tok, img)
    last_patch = img.clone()
    last_patch[:, -8:, -8:] = 255 - last_patch[:, -8:, -8:]
    m(tok, last_patch)
    m((tok + 1) % 40, img)
    base, patch_changed, text_changed = states
    assert not torch.allclose(base[:, 0], patch_changed[:, 0], atol=1e-6)
    assert torch.allclose(base[:, :64], text_changed[:, :64], atol=1e-6)


def test_untrained_in_fusion_equals_encoder_free():
    img, tok = inputs()
    free, fused = build("encoder_free"), build("in_fusion", seed=1)
    missing, unexpected = fused.load_state_dict(free.state_dict(), strict=False)
    assert missing and not unexpected
    assert torch.allclose(free(tok, img), fused(tok, img), atol=1e-5)


def test_in_fusion_modules_never_touch_text_only_rows():
    img, tok = inputs()
    m = build("in_fusion")
    text_before, image_before = m(tok), m(tok, img)
    wake(m)
    assert torch.equal(text_before, m(tok))
    assert not torch.allclose(image_before, m(tok, img), atol=1e-3)


def test_in_fusion_sits_in_the_earliest_layers():
    m = Model(Config(design="in_fusion"))
    has = [b.vision is not None for b in m.blocks]
    assert has == [True, True] + [False] * 6


def test_encoder_and_in_fusion_have_matched_vision_budgets_and_the_same_backbone():
    size = {d: Model(Config(design=d)) for d in DESIGNS}
    vision = {d: sum(p.numel() for p in m.vision_only_parameters()) for d, m in size.items()}
    total = {d: sum(p.numel() for p in m.parameters()) for d, m in size.items()}
    assert abs(vision["in_fusion"] / vision["encoder"] - 1) < 0.02
    assert len({total[d] - vision[d] for d in DESIGNS}) == 1
    backbone = total["encoder"] - vision["encoder"]
    assert 0.22 < vision["encoder"] / backbone < 0.32      # paper: 0.28-0.29
    assert vision["encoder_free"] / backbone < 0.03


@pytest.mark.parametrize("design", DESIGNS)
def test_compute_accounting_matches_pytorchs_own_counter(design):
    img, tok = inputs(3)
    m = build(design)

    def counted(*args):
        with sdpa_kernel(SDPBackend.MATH), FlopCounterMode(display=False) as c, torch.no_grad():
            m(*args)
        return 3 * c.get_total_flops()

    assert train_flops(m.cfg, image_rows=3, text_rows=0, text_len=12) == pytest.approx(counted(tok, img), rel=0.01)
    assert train_flops(m.cfg, image_rows=0, text_rows=3, textonly_len=12) == pytest.approx(counted(tok), rel=0.01)


def test_compute_order_matches_the_designs():
    cost = {d: train_flops(Config(design=d), image_rows=1, text_rows=0) for d in DESIGNS}
    assert cost["encoder_free"] < cost["in_fusion"]
    assert cost["in_fusion"] == pytest.approx(cost["encoder"], rel=0.05)
