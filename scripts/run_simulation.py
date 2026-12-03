"""Generate phase-separation snapshots and animations for both initial compositions."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import numpy as np

from chspectral.simulation import coeff_sets, simulate_on_grid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true",
                        help="Use the original 256 × 256 grid and time steps.")
    parser.add_argument("--output", type=Path, default=Path("figures/generated"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    L = 0.5
    n = 256 if args.full else 64
    T = 4 if args.full else 0.08
    steps = 40000 if args.full else 400
    x = np.linspace(0, L, n, endpoint=False)
    grid_x, grid_y = np.meshgrid(x, x)
    params = dict(X=grid_x, Y=grid_y, L=L, kappa=0.0025**2, seed=12345,
                  coeffs=coeff_sets["coeffs_1"], t0=0)
    for base, tag, early_time in [(0.0, "0", 0.001), (-0.45, "m045", 0.002)]:
        early = simulate_on_grid(early_time, early_time / steps, "song", base=base, **params)
        run = simulate_on_grid(T, T / steps, "song", base=base, **params)
        # Match the four early frames, four coarsening frames and final frame.
        frames = [early[4][i] for i in (0, 67, 133, 200)]
        first_late = 1 if args.full else 6
        frames.extend(run[4][i] for i in (first_late, 67, 133, 199, 200))
        fig, ax = plt.subplots(figsize=(6, 5), layout="constrained")
        im = ax.imshow(frames[0][0], cmap="RdBu_r", origin="lower", extent=[0, L, 0, L],
                       vmin=-1, vmax=1, interpolation="nearest")
        ax.set(xlabel="x", ylabel="y")
        fig.colorbar(im, ax=ax, label="Concentration u")

        def draw(frame):
            field, time = frame
            im.set_data(field)
            ax.set_title(f"Base concentration {base:g}, t = {time:.4f}")
            return (im,)

        draw(frames[-1])
        fig.savefig(args.output / f"snapshot_base_{tag}.png", dpi=150)
        movie = FuncAnimation(fig, draw, frames=frames, cache_frame_data=False)
        movie.save(args.output / f"gif_base_{tag}.gif", writer=PillowWriter(fps=1))
        plt.close(fig)
        print(f"base={base:g}, maximum mass drift={np.max(np.abs(run[0] - run[0][0])):.3g}")


if __name__ == "__main__":
    main()
