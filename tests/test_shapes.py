import pytest

from waveform_cnn.shapes import conv_output_length, layer_output_length


def test_known_values():
    assert conv_output_length(128, 4, stride=2, padding=1) == 64
    assert layer_output_length(32, {"type": "conv", "kernel_size": 3, "stride": 1, "padding": 1}) == 32
    assert layer_output_length(32, {"type": "pool", "kernel_size": 2}) == 16  # stride defaults to kernel


@pytest.mark.parametrize("args", [(128, -4), (128, 200), (0, 3)])
def test_invalid(args):
    with pytest.raises(ValueError):
        conv_output_length(*args)


def test_bad_layer_type():
    with pytest.raises(ValueError):
        layer_output_length(32, {"type": "bogus", "kernel_size": 3})
