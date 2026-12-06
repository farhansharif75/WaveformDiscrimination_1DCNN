import pytest
import torch
from torch import nn

import legacy_reference as legacy
from waveform_cnn import MODEL_CONFIGS, build_model
from waveform_cnn.checkpoint import load_checkpoint, save_checkpoint
from waveform_cnn.model import WaveformCNN


@pytest.mark.parametrize("name", sorted(MODEL_CONFIGS))
def test_matches_original_implementation(name):
    """Same config -> same state-dict keys/shapes and identical outputs once weights are copied."""
    cfg = MODEL_CONFIGS[name]
    old = legacy.WF1D_CNN(1000, cfg["layers_config"], cfg["fc_layers_config"]).eval()
    new = build_model(name).eval()
    assert list(old.state_dict()) == list(new.state_dict())
    new.load_state_dict(old.state_dict())  # raises on any key/shape mismatch
    x = torch.randn(16, 1, 1000)
    torch.testing.assert_close(new(x), old(x))


def test_feature_maps_match_original_shapes():
    model = build_model("reference").eval()
    out, maps = model(torch.randn(2, 1, 1000), return_feature_maps=True)
    assert out.shape == (2, 1)
    assert [tuple(m.shape) for m in maps] == [(2, 7, 999), (2, 14, 498)]


def test_output_is_probability():
    p = build_model("model_2")(torch.randn(8, 1, 1000))
    assert ((p >= 0) & (p <= 1)).all()


def test_reference_has_no_hidden_activation_by_default():
    """Documents the original behaviour: single FC config -> Linear, Linear, Sigmoid."""
    kinds = [type(m) for m in build_model("reference").fc_layers]
    assert kinds == [nn.Linear, nn.Linear, nn.Sigmoid]
    kinds = [type(m) for m in build_model("reference", activate_last_hidden=True).fc_layers]
    assert kinds == [nn.Linear, nn.ReLU, nn.Dropout, nn.Linear, nn.Sigmoid]


def test_act_fn_alias_is_honoured():
    m = WaveformCNN(100, [{"type": "conv", "in_channels": 1, "out_channels": 2, "kernel_size": 3,
                           "act_fn": nn.Tanh}], [{"out_features": 4}])
    assert any(isinstance(l, nn.Tanh) for l in m.cp_layers)


def test_channel_mismatch_warns_and_corrects():
    layers = [{"type": "conv", "in_channels": 1, "out_channels": 4, "kernel_size": 3},
              {"type": "conv", "in_channels": 99, "out_channels": 8, "kernel_size": 3}]
    with pytest.warns(UserWarning):
        m = WaveformCNN(50, layers, [{"out_features": 4}])
    assert m.cp_layers[2].in_channels == 4


@pytest.mark.parametrize("bad", [
    dict(layers_config=[{"type": "pool", "kernel_size": 2}], fc_layers_config=[{"out_features": 4}]),
    dict(layers_config=[{"type": "conv", "in_channels": 1, "out_channels": 2}], fc_layers_config=[{"out_features": 4}]),
    dict(layers_config=[{"type": "lstm"}], fc_layers_config=[{"out_features": 4}]),
    dict(layers_config=[{"type": "conv", "in_channels": 1, "out_channels": 2, "kernel_size": 3}], fc_layers_config=[]),
])
def test_invalid_configs_raise(bad):
    with pytest.raises(ValueError):
        WaveformCNN(100, **bad)


def test_checkpoint_roundtrip_and_legacy_format(tmp_path):
    model = build_model("model_1")
    opt = torch.optim.Adam(model.parameters())
    save_checkpoint(tmp_path / "new.pth", model, opt)
    # legacy notebook format
    torch.save({"model_1_state_dict": model.state_dict(),
                "optimizer_1_state_dict": opt.state_dict()}, tmp_path / "old.pth")
    x = torch.randn(4, 1, 1000)
    for name in ("new.pth", "old.pth"):
        fresh = build_model("model_1")
        opt2 = torch.optim.Adam(fresh.parameters())
        load_checkpoint(tmp_path / name, fresh, opt2)
        torch.testing.assert_close(fresh.eval()(x), model.eval()(x))
