import os
import numpy as np
import matplotlib.pyplot as plt
from src_python.train_pinn import train_arbitrage_free_pinn


def generate_manuscript_plots(output_path: str = "../data/volatility_surface.png"):
    print("[PLOTTER] Training Arbitrage-Free PINN and generating 3D Implied Volatility surface...")
    result = train_arbitrage_free_pinn(epochs=80)

    strikes = np.array(result["strikes"])
    maturities = np.array(result["maturities"])
    iv_surface = np.array(result["iv_surface_pct"])
    spot = result["spot"]

    K, Tau = np.meshgrid(np.log(strikes / spot), maturities * 365.0)

    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection="3d")
    surf = ax.plot_surface(K, Tau, iv_surface, cmap="viridis", edgecolor="none")

    ax.set_title("Arbitrage-Free Implied Volatility Surface (PINN)", fontsize=12)
    ax.set_xlabel("Log-Moneyness ln(K/S)", fontsize=10)
    ax.set_ylabel("Time to Maturity (Days)", fontsize=10)
    ax.set_zlabel("Implied Volatility (%)", fontsize=10)
    fig.colorbar(surf, shrink=0.5, aspect=5)

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[PLOTTER] Publication figure successfully saved to: {output_path}")


if __name__ == "__main__":
    generate_manuscript_plots()