import numpy as np
import torch

from glassbox_roar.model import GlassBox, exact_attribution
from glassbox_roar.normalize import fit_normalizer
from glassbox_roar.selection import display_mask, keep_selected

N_UNITS, N_REGIONAL = 6, 3


def test_masked_units_equal_baseline_zero():
    rng = np.random.default_rng(0)
    raw = rng.normal(size=(50, 2 * N_UNITS)).astype(np.float32)
    norm = fit_normalizer(raw, np.arange(50), np.ones(50, bool), N_UNITS)
    assert np.all(norm.base[:N_UNITS] == 0)
    np.testing.assert_allclose(norm.base[N_UNITS:], raw[:, N_UNITS:].mean(0), rtol=1e-5)
    mask = np.zeros((50, N_UNITS), bool); mask[:, 0] = True
    x = keep_selected(norm(raw), mask)
    assert np.all(x[:, 1:N_UNITS] == 0) and np.all(x[:, N_UNITS + 1:] == 0)
    assert np.allclose(x[:, 0], raw[:, 0] / norm.scale[0])


def test_display_rule_thresholds_and_rounding():
    raw = np.zeros((1, 2 * N_UNITS), np.float32)
    raw[0, :N_UNITS] = [0.25, -0.19996, 0.1, 0.1, -0.09996, 0.05]
    mask = display_mask(raw, N_UNITS, N_REGIONAL, top_k=2, regional_threshold=0.2, site_threshold=0.1)
    assert mask[0].tolist() == [True, True, False, True, True, False]


def test_glass_box_is_bias_free_and_exact():
    torch.manual_seed(0)
    model = GlassBox(8, hidden_size=16, n_layers=3, dropout=0.2)
    assert all(not isinstance(m, torch.nn.Linear) or m.bias is None for m in model.modules())
    contributions, logits = exact_attribution(model, torch.randn(32, 8))
    torch.testing.assert_close(contributions.sum(1), logits, atol=1e-4, rtol=1e-4)


def test_ranked_mask_respects_per_view_counts():
    from glassbox_roar.selection import ranked_mask
    scores = np.array([[0.1, -0.9, 0.5, 0.2, -0.3, 0.0]])
    mask = ranked_mask(scores, np.array([[2, 1]]), N_REGIONAL)
    assert mask[0].tolist() == [False, True, True, False, True, False]
    assert not ranked_mask(scores, np.array([[0, 0]]), N_REGIONAL).any()


def test_head_bias_decomposition_is_exact():
    torch.manual_seed(0)
    model = GlassBox(8, hidden_size=16, n_layers=3, dropout=0.2, head_bias=True)
    with torch.no_grad():
        model.head.bias.fill_(-1.5)
    contributions, logits = exact_attribution(model, torch.randn(32, 8))
    torch.testing.assert_close(contributions.sum(1) - 1.5, logits, atol=1e-4, rtol=1e-4)


def test_swap_values_keeps_selection_and_per_unit_values():
    from glassbox_roar.cli import swap_values
    rng = np.random.default_rng(0)
    raw = rng.normal(size=(40, 2 * N_UNITS)).astype(np.float32)
    mask = rng.random((40, N_UNITS)) < 0.5
    out = swap_values(raw, mask, N_UNITS, rng)
    for u in range(N_UNITS):
        sel = mask[:, u]
        assert np.array_equal(out[~sel, u], raw[~sel, u])
        assert sorted(out[sel, u]) == sorted(raw[sel, u])
        assert sorted(zip(out[sel, u], out[sel, u + N_UNITS])) == sorted(zip(raw[sel, u], raw[sel, u + N_UNITS]))


def test_donor_fill_keeps_selected_and_copies_donor():
    import numpy as np
    from glassbox_roar.donor import donor_fill
    rng = np.random.default_rng(0)
    own, donor = rng.normal(size=(5, 8)), rng.normal(size=(5, 8))
    mask = rng.random((5, 4)) < 0.5
    out = donor_fill(own, mask, donor)
    keep = np.concatenate([mask, mask], 1)
    assert np.allclose(out[keep], own[keep]) and np.allclose(out[~keep], donor[~keep])


def test_prelu_slope_refreshes_after_load_state_dict():
    """Loading new weights into a model already used in eval mode must not keep the old cached slope."""
    from glassbox_roar.model import VmapPReLU
    torch.manual_seed(0)
    a, b = GlassBox(8, hidden_size=16, n_layers=3, dropout=0.0), GlassBox(8, hidden_size=16, n_layers=3, dropout=0.0)
    with torch.no_grad():
        for m in b.modules():
            if isinstance(m, VmapPReLU):
                m.weight.fill_(0.5)
    x = torch.randn(32, 8)
    a.eval(); a(x)  # populates the cache with a's slopes
    a.load_state_dict(b.state_dict())
    a.eval(); b.eval()
    torch.testing.assert_close(a(x), b(x))


def test_each_budget_uses_its_own_reference():
    from glassbox_roar.selection import MASK_ONLY_PREFIX
    from glassbox_roar.summary import reference
    assert reference("glassbox_matched") == "evee"
    assert reference("glassbox_fixed") == "delta_fixed"
    assert reference("glassbox_pooled") == "delta_pooled"
    assert reference(MASK_ONLY_PREFIX + "treeshap_pooled") == MASK_ONLY_PREFIX + "delta_pooled"
    for ref_arm in ("full", "evee", "delta_fixed", "delta_pooled"):
        assert reference(ref_arm) is None and reference(MASK_ONLY_PREFIX + ref_arm) is None


def test_resolved_config_follows_data_root_override(tmp_path, monkeypatch):
    """An old absolute config.resolved.yaml and a new portable one both honour $GLASSBOX_ROAR_DATA."""
    import yaml
    from glassbox_roar.config import DATA_ENV, load_config, portable
    old_root, new_root = tmp_path / "authors", tmp_path / "mine"
    absolute = {"data_root": str(old_root),
                "data": {"cohort": str(old_root / "a/cohort.parquet"), "features": str(old_root / "b/x.npy"),
                         "target": "c/t.npy", "feature_names": "d/names.json"}}
    path = tmp_path / "config.resolved.yaml"
    path.write_text(yaml.safe_dump(absolute))
    monkeypatch.setenv(DATA_ENV, str(new_root))
    config = load_config(path)
    assert config["data_root"] == str(new_root)
    assert config["data"]["cohort"] == str(new_root / "a/cohort.parquet")
    assert config["data"]["features"] == str(new_root / "b/x.npy")
    assert config["data"]["target"] == str(new_root / "c/t.npy")
    written = portable(config)
    assert written["data"]["cohort"] == "a/cohort.parquet" and config["data"]["cohort"].startswith(str(new_root))
    monkeypatch.delenv(DATA_ENV)
    path.write_text(yaml.safe_dump(written))
    assert load_config(path)["data"]["features"] == str(new_root / "b/x.npy")
    assert load_config(path, data_root=old_root)["data"]["features"] == str(old_root / "b/x.npy")


def test_distance_inputs_follow_the_regional_mask():
    """Each regional head's 7 distance inputs are kept only when the head is selected; site heads have none."""
    import pytest
    from glassbox_roar.normalize import Normalizer
    from glassbox_roar.train import distance_inputs, model_inputs
    rng = np.random.default_rng(0)
    n, n_units, n_regional = 5, 6, 3
    distance = rng.integers(-1, 2, (n, n_regional * 7)).astype(np.int8)
    mask = np.zeros((n, n_units), bool); mask[:, 1] = True; mask[:, 4] = True  # regional head 1, site head 4
    d = distance_inputs(distance, mask, n_regional).reshape(n, n_regional, 7)
    assert np.all(d[:, [0, 2]] == 0) and np.array_equal(d[:, 1], distance.reshape(n, n_regional, 7)[:, 1])
    assert np.array_equal(distance_inputs(distance, None, n_regional), distance.astype(np.float32))
    config = {"data": {"n_units": n_units, "n_regional": n_regional, "distance": "d.npy"},
              "model": {"intercept": "head"}}
    norm = Normalizer(np.zeros(2 * n_units, np.float32), np.ones(2 * n_units, np.float32), np.zeros(2 * n_units, np.float32))
    raw = rng.normal(size=(n, 2 * n_units)).astype(np.float32)
    assert model_inputs(raw, norm, mask, config, distance).shape == (n, 2 * n_units + n_regional * 7)
    with pytest.raises(ValueError):
        model_inputs(raw, norm, mask, config)  # distance configured but not passed
