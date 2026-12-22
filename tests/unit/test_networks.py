import pytest
import torch

from clocksmith.config import load_config
from clocksmith.models.networks import CNN, MLP
from clocksmith.models.neural import build_network


@pytest.mark.parametrize("network", [CNN, MLP])
@pytest.mark.parametrize("n_outputs", [1, 4])
def test_output_shape(network, n_outputs):
    model = network(n_genes=50, n_outputs=n_outputs)
    assert model(torch.randn(8, 50)).shape == (8, n_outputs)


def test_cnn_default_parameter_count_matches_published_model():
    # 15,992 genes and four age classes: the model saved by TimeFlies 1.0.
    model = CNN(n_genes=15_992, n_outputs=4)
    assert sum(p.numel() for p in model.parameters()) == 1_540_068


def test_cnn_block_is_a_linear_layer_on_the_centre_tap():
    """With a length-one sequence axis, only the middle kernel tap sees data."""
    model = CNN(n_genes=20, n_outputs=3).eval()
    conv = model.features[0]
    x = torch.randn(5, 20)

    expected = x @ conv.weight[:, :, 1].T + conv.bias
    torch.testing.assert_close(conv(x.unsqueeze(-1)).squeeze(-1), expected, atol=1e-6, rtol=0)


def test_cnn_stacks_blocks_and_skips_pooling_when_pool_size_is_none():
    model = CNN(
        n_genes=30,
        n_outputs=2,
        filters=(16, 8),
        kernel_sizes=(3, 3),
        strides=(1, 1),
        paddings=("same", "same"),
        pool_sizes=(2, None),
        pool_strides=(2, None),
        dense_units=(12, 6),
    )
    assert sum(isinstance(m, torch.nn.Conv1d) for m in model.features) == 2
    assert sum(isinstance(m, torch.nn.MaxPool1d) for m in model.features) == 1
    assert model(torch.randn(4, 30)).shape == (4, 2)


def test_cnn_rejects_mismatched_block_settings():
    with pytest.raises(ValueError, match="one entry per convolution block"):
        CNN(n_genes=10, n_outputs=2, filters=(8, 8))


def test_cnn_rejects_same_padding_with_stride():
    with pytest.raises(ValueError, match="stride of 1"):
        CNN(n_genes=10, n_outputs=2, strides=(2,))


def test_unknown_activation_names_the_options():
    with pytest.raises(ValueError, match="relu"):
        MLP(n_genes=10, n_outputs=2, activation="swishy")


def test_initialisation_is_glorot_with_zero_bias():
    torch.manual_seed(0)
    layer = MLP(n_genes=400, n_outputs=2, hidden_layers=(300,)).layers[0]
    limit = (6 / (400 + 300)) ** 0.5
    assert layer.weight.abs().max() <= limit
    assert layer.weight.abs().max() > 0.95 * limit
    assert torch.count_nonzero(layer.bias) == 0


def test_timeflies_preset_builds_the_three_block_network():
    network = build_network(load_config(preset="timeflies"), n_genes=50, n_outputs=4)

    convolutions = [m for m in network.modules() if isinstance(m, torch.nn.Conv1d)]
    assert [c.out_channels for c in convolutions] == [32, 64, 128]
    assert network(torch.randn(8, 50)).shape == (8, 4)


def test_timeflies_fixed_weights_give_the_expected_logits_and_running_mean():
    """A single active channel has an analytic result through the entire preset."""
    torch.manual_seed(42)
    model = build_network(load_config(preset="timeflies"), n_genes=2, n_outputs=4)
    with torch.no_grad():
        for layer in model.modules():
            if isinstance(layer, torch.nn.Conv1d):
                layer.weight.zero_()
                layer.weight[0, 0, 1] = 1
            elif isinstance(layer, torch.nn.Linear):
                layer.weight.zero_()
                layer.weight[0, 0] = 1
        x = torch.tensor([[2.0, 1.0], [4.0, 0.0]])
        # Three batch norm layers divide by sqrt(1 + 0.001) at inference.
        expected = torch.zeros(2, 4)
        expected[:, 0] = x[:, 0] / 1.001**1.5
        torch.testing.assert_close(model.eval()(x), expected, atol=1e-6, rtol=1e-6)
        model.train()(x)
        # First batch mean is 3, with a 1% weight in the running estimate.
        assert model.features[1].running_mean[0].item() == pytest.approx(0.03)
