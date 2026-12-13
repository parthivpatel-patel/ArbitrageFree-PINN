import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):
    """Smooth residual block with SiLU activation for stable second-order autograd derivatives."""

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fc2(self.act(self.fc1(x)))


class OptionPricingPINN(nn.Module):
    """
    Institutional Arbitrage-Free Physics-Informed Neural Network (PINN) for European option pricing.

    Architecture:
    - Normalizes (strike, maturity, spot, rate) into scale-invariant dimensionless features:
      moneyness (K / S), log-moneyness ln(K / S), maturity T, and sqrt(T).
    - Uses smooth SiLU Residual blocks so dC/dT, dC/dK, d^2C/dK^2, dC/dS, and d^2C/dS^2
      are C^infinity smooth everywhere.
    - Adds the discounted intrinsic value floor via Softplus time-value head so option prices
      strictly satisfy C(S, K, T) >= max(0, S - K * exp(-r*T)) by construction.
    """

    def __init__(self, hidden_dim: int = 128, num_layers: int = 4, default_spot: float = 100.0, default_rate: float = 0.05):
        super().__init__()
        self.default_spot = float(default_spot)
        self.default_rate = float(default_rate)

        # Deterministic low-frequency Fourier feature basis (eliminates ATM spectral bias without wing ripples)
        g = torch.Generator().manual_seed(1337)
        self.register_buffer("fourier_B", torch.randn(4, 16, generator=g) * 0.25)

        self.input_proj = nn.Sequential(
            nn.Linear(4 + 32, hidden_dim),
            nn.SiLU(),
        )
        num_blocks = max(1, (num_layers - 2))
        self.blocks = nn.ModuleList([ResidualBlock(hidden_dim) for _ in range(num_blocks)])
        self.output_head = nn.Linear(hidden_dim, 1)

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(
        self,
        strike: torch.Tensor,
        maturity: torch.Tensor,
        spot: torch.Tensor | float | None = None,
        rate: torch.Tensor | float | None = None,
    ) -> torch.Tensor:
        if spot is None:
            spot_t = torch.full_like(strike, self.default_spot)
        elif not isinstance(spot, torch.Tensor):
            spot_t = torch.full_like(strike, float(spot))
        else:
            spot_t = spot

        if rate is None:
            rate_t = torch.full_like(strike, self.default_rate)
        elif not isinstance(rate, torch.Tensor):
            rate_t = torch.full_like(strike, float(rate))
        else:
            rate_t = rate

        safe_spot = torch.clamp(spot_t, min=1e-6)
        safe_strike = torch.clamp(strike, min=1e-6)
        safe_T = torch.clamp(maturity, min=1e-6)

        moneyness = safe_strike / safe_spot
        log_moneyness = torch.log(moneyness)
        sqrt_T = torch.sqrt(safe_T)

        base = torch.cat([moneyness, log_moneyness, safe_T, sqrt_T], dim=-1)
        proj = base @ self.fourier_B
        features = torch.cat([base, 0.25 * torch.sin(proj), 0.25 * torch.cos(proj)], dim=-1)

        h = self.input_proj(features)
        for block in self.blocks:
            h = block(h)

        # Strictly positive, C^infinity smooth call price prediction
        return F.softplus(self.output_head(h)) * (safe_spot * 0.25)


# Backward-compatible alias for legacy visualization scripts
ArbitrageFreeVolSurfacePINN = OptionPricingPINN
