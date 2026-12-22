import numpy as np
import pytest
import torch
from scipy import sparse

from clocksmith.config import TrainingConfig
from clocksmith.errors import ConfigError
from clocksmith.models.networks import MLP
from clocksmith.models.training import fit, predict
from clocksmith.utils.device import resolve_device


def make_blobs(n_cells=240, n_genes=12, n_classes=3, seed=0):
    """Well-separated classes: each class has its own block of high genes."""
    rng = np.random.default_rng(seed)
    y = rng.integers(n_classes, size=n_cells)
    x = rng.normal(size=(n_cells, n_genes)).astype(np.float32)
    block = n_genes // n_classes
    for label in range(n_classes):
        x[y == label, label * block : (label + 1) * block] += 4.0
    return x, y


def small_mlp(n_outputs=3, seed=0):
    torch.manual_seed(seed)
    return MLP(n_genes=12, n_outputs=n_outputs, hidden_layers=(16,), dropout=0.0)


def test_classifier_learns_separable_classes():
    x, y = make_blobs()
    model = small_mlp()
    history = fit(
        model,
        x[:180],
        y[:180],
        x[180:],
        y[180:],
        task="classification",
        settings=TrainingConfig(epochs=30),
        seed=42,
        device="cpu",
    )

    probabilities = predict(model, x[180:], task="classification", device="cpu")
    assert probabilities.shape == (60, 3)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, atol=1e-5)
    assert (probabilities.argmax(axis=1) == y[180:]).mean() > 0.95
    assert history.metrics["val_loss"][-1] < history.metrics["val_loss"][0]


def test_regression_predicts_one_value_per_cell():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(200, 12)).astype(np.float32)
    y = 3.0 * x[:, 0] - 2.0 * x[:, 1]
    model = small_mlp(n_outputs=1)
    history = fit(
        model,
        x[:160],
        y[:160],
        x[160:],
        y[160:],
        task="regression",
        settings=TrainingConfig(epochs=60, learning_rate=1e-2),
        seed=42,
        device="cpu",
    )

    predictions = predict(model, x[160:], task="regression", device="cpu")
    assert predictions.shape == (40,)
    assert set(history.metrics) == {"loss", "mae", "val_loss", "val_mae"}
    assert np.corrcoef(predictions, y[160:])[0, 1] > 0.95


def test_early_stopping_restores_best_epoch_weights():
    """Fit noise so validation loss turns upward, then check what fit() leaves behind."""
    rng = np.random.default_rng(2)
    x = rng.normal(size=(120, 12)).astype(np.float32)
    y = rng.integers(3, size=120)
    torch.manual_seed(0)
    model = MLP(n_genes=12, n_outputs=3, hidden_layers=(64,), dropout=0.0)
    config = TrainingConfig(epochs=200, patience=3, learning_rate=1e-2, batch_size=16)

    history = fit(
        model,
        x[:80],
        y[:80],
        x[80:],
        y[80:],
        task="classification",
        settings=config,
        seed=42,
        device="cpu",
    )

    val_loss = history.metrics["val_loss"]
    assert history.epochs_run < config.epochs
    assert history.epochs_run == history.best_epoch + config.patience
    assert history.best_val_loss == min(val_loss)

    probabilities = predict(model, x[80:], task="classification", device="cpu")
    restored = -np.log(probabilities[np.arange(40), y[80:]]).mean()
    assert restored == pytest.approx(history.best_val_loss, rel=1e-4)
    assert restored < val_loss[-1]


def test_sparse_and_dense_inputs_train_identically():
    x, y = make_blobs()
    x[x < 0] = 0.0
    histories = []
    for matrix in (x, sparse.csr_matrix(x)):
        history = fit(
            small_mlp(),
            matrix[:180],
            y[:180],
            matrix[180:],
            y[180:],
            task="classification",
            settings=TrainingConfig(epochs=3),
            seed=42,
            device="cpu",
        )
        histories.append(history.metrics["val_loss"])
    np.testing.assert_allclose(histories[0], histories[1], rtol=1e-6)


def test_same_seed_gives_same_run():
    x, y = make_blobs()
    runs = [
        fit(
            small_mlp(seed=7),
            x[:180],
            y[:180],
            x[180:],
            y[180:],
            task="classification",
            settings=TrainingConfig(epochs=4),
            seed=7,
            device="cpu",
        ).metrics["loss"]
        for _ in range(2)
    ]
    assert runs[0] == runs[1]


def test_resolve_device_auto_returns_an_available_device():
    device = resolve_device("auto")
    assert device.type in {"cuda", "xpu", "mps", "cpu"}
    torch.zeros(1, device=device)


def test_without_an_accelerator_only_auto_falls_back_to_cpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.xpu, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)

    assert resolve_device("auto").type == "cpu"
    with pytest.raises(ConfigError, match="'mps'"):
        resolve_device("mps")


@pytest.mark.skipif(torch.cuda.is_available(), reason="needs a machine without CUDA")
def test_resolve_device_rejects_unavailable_cuda():
    with pytest.raises(ConfigError, match="cuda"):
        resolve_device("cuda")


def test_a_lone_trailing_cell_does_not_break_batch_normalisation():
    """33 cells in batches of 32 would leave one cell for batch norm to choke on."""
    from clocksmith.models.networks import CNN

    x, y = make_blobs(n_cells=66)
    torch.manual_seed(0)
    model = CNN(n_genes=12, n_outputs=3, filters=(8,), dense_units=(8,))
    history = fit(
        model,
        x[:33],
        y[:33],
        x[33:],
        y[33:],
        task="classification",
        settings=TrainingConfig(epochs=2),
        seed=42,
        device="cpu",
    )
    assert history.epochs_run == 2


def test_every_cell_is_used_exactly_once_per_epoch():
    from clocksmith.models.training import _batches

    x = np.arange(33, dtype=np.float32).reshape(-1, 1)
    batches = list(_batches(x, np.arange(33), 8, torch.device("cpu"), np.random.default_rng(0)))
    assert [len(labels) for _, labels in batches] == [8, 8, 8, 9]
    assert sorted(torch.cat([labels for _, labels in batches]).tolist()) == list(range(33))


def test_divergence_is_reported_not_returned():
    from clocksmith.errors import ClocksmithError

    x, y = make_blobs()
    x[0, 0] = np.nan
    with pytest.raises(ClocksmithError, match="not a finite number"):
        fit(
            small_mlp(),
            x[:180],
            y[:180],
            x[180:],
            y[180:],
            task="classification",
            settings=TrainingConfig(epochs=2),
            seed=42,
            device="cpu",
        )


def test_auto_picks_an_intel_gpu_when_there_is_no_nvidia_or_amd_one(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.xpu, "is_available", lambda: True)
    assert resolve_device("auto").type == "xpu"


def test_resolve_device_rejects_an_unavailable_intel_gpu(monkeypatch):
    monkeypatch.setattr(torch.xpu, "is_available", lambda: False)
    with pytest.raises(ConfigError, match="'xpu'"):
        resolve_device("xpu")


def test_adam_first_step_with_a_gradient_comparable_to_epsilon():
    """Changing Adam's epsilon to the PyTorch default moves this step by over 40%."""
    model = torch.nn.Linear(1, 1, bias=False)
    torch.nn.init.zeros_(model.weight)
    x = np.full((2, 1), 1e-7, dtype=np.float32)
    y = np.ones(2, dtype=np.float32)
    fit(
        model,
        x,
        y,
        x,
        y,
        task="regression",
        settings=TrainingConfig(epochs=1, learning_rate=0.001),
        seed=42,
        device="cpu",
    )
    # MSE gradient = -2e-7. The first bias-corrected Adam step has magnitude
    # learning_rate * abs(gradient) / (abs(gradient) + 1e-7).
    assert model.weight.item() == pytest.approx(0.000666666667, abs=1e-9)
