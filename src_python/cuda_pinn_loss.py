import torch
import torch.nn as nn


class ArbitrageFreePINNLoss(nn.Module):
    """
    Institutional-grade Physics-Informed Neural Network (PINN) loss function
    enforcing static no-arbitrage conditions for European call option surfaces:
    1. Data Fidelity: MSE against market / stochastic-volatility option quotes
    2. Calendar Spread Arbitrage: dC/dT >= 0
    3. Butterfly Spread Arbitrage: d^2C/dK^2 >= 0 (non-negative state-price density)
    4. Strike Monotonicity: -exp(-r*T) <= dC/dK <= 0
    """

    def __init__(
        self,
        lambda_data: float = 1.0,
        lambda_calendar: float = 20.0,
        lambda_butterfly: float = 50.0,
        lambda_monotonicity: float = 10.0,
    ):
        super().__init__()
        self.mse = nn.MSELoss()
        self.lambda_data = lambda_data
        self.lambda_calendar = lambda_calendar
        self.lambda_butterfly = lambda_butterfly
        self.lambda_monotonicity = lambda_monotonicity

    def forward(
        self,
        model: nn.Module,
        price_pred: torch.Tensor | None,
        price_true: torch.Tensor,
        strike: torch.Tensor,
        maturity: torch.Tensor,
        spot: float | torch.Tensor = 100.0,
        rate: float = 0.05,
    ):
        # Ensure inputs track gradients for higher-order PDE/arbitrage derivatives
        k_in = strike if strike.requires_grad else strike.detach().clone().requires_grad_(True)
        t_in = maturity if maturity.requires_grad else maturity.detach().clone().requires_grad_(True)

        # Single forward pass connected to k_in and t_in
        pred_prices = model(k_in, t_in, spot=spot, rate=rate)

        # 1. Data Pricing Loss
        data_loss = self.mse(pred_prices, price_true)

        # 2. Calendar spread constraint: dC/dT >= 0
        grad_t = torch.autograd.grad(
            outputs=pred_prices,
            inputs=t_in,
            grad_outputs=torch.ones_like(pred_prices),
            create_graph=True,
            retain_graph=True,
            only_inputs=True,
        )[0]
        calendar_penalty = torch.mean(torch.relu(-grad_t) ** 2 + torch.relu(-grad_t))

        # 3. Strike monotonicity: -exp(-rT) <= dC/dK <= 0
        grad_k = torch.autograd.grad(
            outputs=pred_prices,
            inputs=k_in,
            grad_outputs=torch.ones_like(pred_prices),
            create_graph=True,
            retain_graph=True,
            only_inputs=True,
        )[0]
        disc = torch.exp(-rate * t_in)
        mono_upper = torch.relu(grad_k)            # violates dC/dK <= 0
        mono_lower = torch.relu(-disc - grad_k)    # violates dC/dK >= -exp(-rT)
        monotonicity_penalty = torch.mean(mono_upper + mono_lower)

        # 4. Butterfly spread convexity: d^2C/dK^2 >= 0
        grad_kk = torch.autograd.grad(
            outputs=grad_k,
            inputs=k_in,
            grad_outputs=torch.ones_like(grad_k),
            create_graph=True,
            retain_graph=True,
            only_inputs=True,
        )[0]
        butterfly_penalty = torch.mean(torch.relu(-grad_kk) ** 2 + torch.relu(-grad_kk))

        total_loss = (
            self.lambda_data * data_loss
            + self.lambda_calendar * calendar_penalty
            + self.lambda_butterfly * butterfly_penalty
            + self.lambda_monotonicity * monotonicity_penalty
        )

        return total_loss, {
            "total_loss": float(total_loss.item()),
            "data_loss": float(data_loss.item()),
            "calendar_penalty": float(calendar_penalty.item()),
            "butterfly_penalty": float(butterfly_penalty.item()),
            "monotonicity_penalty": float(monotonicity_penalty.item()),
        }
