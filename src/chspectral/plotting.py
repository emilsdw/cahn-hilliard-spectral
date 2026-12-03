import matplotlib.pyplot as plt
import numpy as np


def plot_stability_domain(r, xlim=(-5, 5), ylim=(-5, 5)):
    """Shade the region where the amplification factor has magnitude at most one."""
    x = np.linspace(*xlim, 501)
    y = np.linspace(*ylim, 501)
    X, Y = np.meshgrid(x, y)
    with np.errstate(divide="ignore", invalid="ignore"):
        magnitude = np.abs(r(X + 1j * Y))
    fig, ax = plt.subplots()
    ax.contourf(X, Y, magnitude <= 1, levels=[0.5, 1.5], colors=["#9ac7e0"])
    ax.contour(X, Y, magnitude, levels=[1], colors=["#254f70"])
    ax.set(xlabel="Re(z)", ylabel="Im(z)", aspect="equal")
    ax.set_axisbelow(False)
    ax.grid(True, color="0.35", linestyle=":", linewidth=0.6, alpha=0.5)
    ax.axhline(0, color="0.2", linewidth=0.9, zorder=3)
    ax.axvline(0, color="0.2", linewidth=0.9, zorder=3)
    return ax
