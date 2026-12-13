import logging
import torch

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


class NeuralGreeksCalculator:
    """
    Computes exact institutional Greeks and Breeden-Litzenberger state-price density
    directly from the PINN computational graph via higher-order automatic differentiation:
      - Delta:  dC / dS
      - Gamma:  d^2C / dS^2
      - Theta: -dC / dT
      - Dual-Delta: dC / dK
      - Risk-Neutral Density (Breeden-Litzenberger): exp(r*T) * d^2C / dK^2
    """

    def __init__(self, model):
        self.model = model
        logging.info("Initialized Neural Greeks Calculator.")

    def compute_greeks(
        self,
        strikes: torch.Tensor,
        maturities: torch.Tensor,
        spot: float | torch.Tensor = 100.0,
        rate: float = 0.05,
    ):
        k_in = strikes.detach().clone().requires_grad_(True)
        t_in = maturities.detach().clone().requires_grad_(True)
        if isinstance(spot, torch.Tensor):
            s_in = spot.detach().clone().requires_grad_(True)
        else:
            s_in = torch.full_like(k_in, float(spot), requires_grad=True)

        preds = self.model(k_in, t_in, spot=s_in, rate=rate)
        ones = torch.ones_like(preds)

        # Spot Greeks: Delta & Gamma
        delta = torch.autograd.grad(preds, s_in, grad_outputs=ones, create_graph=True, retain_graph=True)[0]
        gamma = torch.autograd.grad(delta, s_in, grad_outputs=ones, create_graph=False, retain_graph=True)[0]

        # Time decay: Theta = -dC/dT
        dC_dT = torch.autograd.grad(preds, t_in, grad_outputs=ones, create_graph=False, retain_graph=True)[0]
        theta = -dC_dT

        # Strike derivatives & Breeden-Litzenberger risk-neutral PDF
        dC_dK = torch.autograd.grad(preds, k_in, grad_outputs=ones, create_graph=True, retain_graph=True)[0]
        d2C_dK2 = torch.autograd.grad(dC_dK, k_in, grad_outputs=ones, create_graph=False, retain_graph=False)[0]
        rn_density = torch.exp(rate * t_in.detach()) * d2C_dK2

        return {
            "price": preds.detach(),
            "delta": delta.detach(),
            "gamma": gamma.detach(),
            "theta": theta.detach(),
            "dual_delta": dC_dK.detach(),
            "convexity": d2C_dK2.detach(),
            "risk_neutral_density": rn_density.detach(),
        }
