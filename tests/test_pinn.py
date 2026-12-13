import torch
from src_python.pinn_model import OptionPricingPINN
from src_python.cuda_pinn_loss import ArbitrageFreePINNLoss
from src_python.neural_greeks import NeuralGreeksCalculator
from src_python.train_pinn import train_arbitrage_free_pinn


def test_pinn_forward_pass():
    model = OptionPricingPINN()
    strikes = torch.tensor([[100.0], [105.0]], requires_grad=True)
    maturities = torch.tensor([[0.5], [1.0]], requires_grad=True)

    prices = model(strikes, maturities)
    assert prices.shape == (2, 1)
    assert torch.all(prices > 0.0)


def test_arbitrage_free_loss_and_neural_greeks():
    model = OptionPricingPINN()
    criterion = ArbitrageFreePINNLoss()

    strikes = torch.tensor([[100.0], [105.0]], dtype=torch.float32, requires_grad=True)
    maturities = torch.tensor([[0.5], [1.0]], dtype=torch.float32, requires_grad=True)
    preds = model(strikes, maturities)
    true_prices = torch.tensor([[5.0], [3.0]], dtype=torch.float32)

    loss, loss_dict = criterion(model, preds, true_prices, strikes, maturities, spot=100.0)
    assert loss.item() > 0.0
    assert "calendar_penalty" in loss_dict
    assert "butterfly_penalty" in loss_dict
    assert "monotonicity_penalty" in loss_dict

    ng = NeuralGreeksCalculator(model).compute_greeks(strikes, maturities, spot=100.0, rate=0.05)
    assert ng["delta"].shape == (2, 1)
    assert ng["gamma"].shape == (2, 1)
    assert ng["risk_neutral_density"].shape == (2, 1)


def test_pinn_training_achieves_arbitrage_free_surface():
    res = train_arbitrage_free_pinn(epochs=150, spot=100.0, rate=0.05)
    assert res["final_rmse"] < 0.6
    assert res["audit"]["calendar_violations"] == 0
    assert res["audit"]["butterfly_violations"] == 0
    assert res["audit"]["is_arbitrage_free"] is True
