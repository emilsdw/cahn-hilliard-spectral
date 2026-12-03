# Simulation of phase separation in a binary mixture

This project was originally developed by Erik Pakozdi Sande and Emil Sebastian Dyrseth Wullum as part of the course **TMA4320 – Introduction to Scientific Computation** at NTNU in 2025. We have also revisited and published the other two projects from that semester, Project 1 (Model of a random walk in a ratchet potential) and Project 2 (The Josephson effect), which can be found on our respective GitHub profiles.

Erik Pakozdi Sande and Emil Sebastian Dyrseth Wullum have since revisited and further developed this project, fixing bugs, improving the code structure, and reorganizing the implementation.

ChatGPT was used as an AI-assisted tool to help convert the original Jupyter Notebook into a GitHub repository, making the project more accessible and easier to navigate. It was also used to help document and present the previous coding work.

The original assignment associated with this project can be found on the TMA4320 course website for the spring 2025 semester: [https://wiki.math.ntnu.no/tma4320/2025v/start](https://wiki.math.ntnu.no/tma4320/2025v/start)

The original course submission includes a [declaration of AI use](docs/DeclerationOfAIAidsAndTools.pdf).

We use the Cahn–Hilliard equation to simulate how a nearly uniform mixture separates into two phases. With equal proportions, the phases initially form interconnected regions. When one component is less abundant, it forms droplets in the surrounding phase. The original animations show both runs on a periodic $256 \times 256$ grid. Each starts from the same random perturbation added to a different mean concentration.

| Base concentration $0$ | Base concentration $-0.45$ |
| --- | --- |
| ![Interconnected domains coarsen over time](figures/gif_base_0.gif) | ![Droplets of the minority phase grow and merge](figures/gif_base_m045.gif) |

## Background Theory

### Free energy and phase separation

The concentration field $u(x,y,t)$ distinguishes the two phases. The mixing energy density $F(u)=(u^2-1)^2/4$ favours $u=\pm1$, while the gradient term penalizes sharp interfaces. Together they give the total free energy

$$
E[u]=\int_\Omega \left(F(u)+\frac{\kappa}{2}|\nabla u|^2\right)\,dx\,dy.
$$

For constant mobility $M=1$, the chemical potential $\mu$ and concentration obey

$$
\mu=u^3-u-\kappa\Delta u,\qquad \partial_t u=\Delta\mu.
$$

On a periodic domain, the fluxes through opposite edges cancel. The total concentration stays constant while the continuous equation dissipates free energy. As the domains coarsen, their total interface length tends to decrease.

### Fourier spectral method

On the periodic grid, the Laplacian multiplies each Fourier mode by $-|\mathbf{k}|^2$. The fourth-order term therefore contributes $-\kappa|\mathbf{k}|^4\hat u$ to the evolution. We treat this stiff term implicitly and evaluate the cubic term in physical space. We use Song’s three-stage SSP-IMEX Runge–Kutta method to advance the Cahn–Hilliard equation in time and compare it with IMEX backward Euler.[^song] Manufactured solutions give an exact field against which to measure errors.

## Notebook

The [project notebook](notebooks/phase_separation.ipynb) follows the six original tasks in order. The plots and convergence tables for Tasks 1–5 are saved in the notebook. Run Task 6 to regenerate the full-resolution diagnostics.

| Task | Calculation |
| --- | --- |
| 1 | Plot the logarithmic mixing potential and derive symmetry and mass conservation. |
| 2 | Solve the stationary biharmonic equation and measure the spatial error. |
| 3 | Plot stability regions for the $\theta$-method and test time convergence and the explicit time-step limit. |
| 4 | Verify the backward Euler IMEX solver against a manufactured Cahn–Hilliard solution. |
| 5 | Compare four coefficient sets for the Song method with backward Euler. |
| 6 | Track mass, mixing energy and interface energy, and compare the patterns for two starting compositions. |

The reusable functions are in [src/chspectral](src/chspectral/). The notebook retains the derivations, experiment settings, and discussion.

## Run

From the project directory, create an environment and install the dependencies.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
jupyter lab notebooks/phase_separation.ipynb
```

Use **Restart Kernel and Run All Cells** to repeat the exercises in order. Task 6 runs eight simulations up to $T=4$ and two additional 40,000-step simulations to resolve the early separation. The notebook keeps the original grid, time steps, and random seed (12345).

For a short run, use `python scripts/run_simulation.py`. It writes two final snapshots and two GIFs to `figures/generated/` using a $64\times64$ grid. Add `--full` to recreate the nine-frame animations at the original resolution and time horizon. The two commands write to the same output directory. Use `--output PATH` to keep separate runs.

[^song]: Huailing Song (2016). [Energy SSP-IMEX Runge–Kutta methods for the Cahn–Hilliard equation](https://www.sciencedirect.com/science/article/pii/S0377042715003921). *Journal of Computational and Applied Mathematics*, 292, 576–590.

[MIT License](LICENSE)
