import numpy as np
from scipy.fft import ifft2

from .diagnostics import F, interface_energy_fourier
from .timestepping import cahn_hilliard_backward_euler, cahn_hilliard_imex_song

coeff_sets = {
    "coeffs_1": {
        'alpha10': 1.5, 'alpha11': -0.5,
        'alpha20': 0.0, 'alpha21': 0.0, 'alpha22': 1.0,
        'beta1': 0.5, 'beta2': 1.0
    },
    "coeffs_2": {
        'alpha10': 2, 'alpha11': -1,
        'alpha20': 0.5, 'alpha21': 0.0, 'alpha22': 0.5,
        'beta1': 1.0, 'beta2': 1.0
    },
    "coeffs_3": {
        'alpha10': 2.0, 'alpha11': -1.0,
        'alpha20': 0.0, 'alpha21': 0.5, 'alpha22': 0.5,
        'beta1': 1.0, 'beta2': 0.5
    },
    "coeffs_4": {
        'alpha10': 5/2, 'alpha11': -3/2,
        'alpha20': 2/3, 'alpha21': 0.0, 'alpha22': 1/3,
        'beta1': 3/2, 'beta2': 1.0
    }
}


def simulate_on_grid(T, dt, solver_type, *, base, t0, X, Y, L, seed, coeffs, kappa):
    """
    Run a Cahn-Hilliard phase separation simulation from time t0 to T.

    Parameters:
      T (float): Final time.
      dt (float): Time step size.
      solver_type (str): 'song' or 'euler'.
      base (float, optional): Mean around which to add random noise (default 0).
      X, Y (ndarray): Periodic coordinate grids on the square domain of side L.
      seed (int): Seed for the initial random field.
      coeffs (dict): Stage coefficients for the Song method.
      kappa (float): Gradient energy coefficient.
      t0 (float): Start time (default 0.0).

    Returns:
      tuple: Arrays for mass, mixing energy, interface energy, total energy,
             list of snapshots (U, t), and array of times.
    """
    if dt <= 0 or T <= t0:
        raise ValueError("Require dt > 0 and T > t0.")
    Nt = max(1, round((T - t0) / dt))
    Nx, Ny = X.shape[1], Y.shape[0]
    dx, dy = L / Nx, L / Ny
    if base is None:
        base = 0.0

    #Save a snapshot every 'stride' steps
    stride = max(1, Nt // 200)


    #random perturbation
    rng = np.random.default_rng(seed)
    noise = 0.05
    U0 = np.full((Ny, Nx), base) + noise * rng.standard_normal((Ny, Nx))


    #Select solver
    if solver_type == 'song':
        solver = cahn_hilliard_imex_song(
            kappa=kappa, X=X, Y=Y, U0=U0,
            t0=t0, T=T, Nt=Nt,
            g=None, coeffs=coeffs, alpha=1.5
        )
    elif solver_type == 'euler':
        solver = cahn_hilliard_backward_euler(
            kappa=kappa, X=X, Y=Y, U0=U0,
            t0=t0, T=T, Nt=Nt,
            g=None, alpha=1.5
        )

    else:
        raise ValueError("solver_type must be song or euler")

    #Numpy arrays for the masses, energies and snapshots
    mass_arr = np.empty(Nt + 1)
    emix_arr = np.empty(Nt + 1)
    eint_arr = np.empty(Nt + 1)
    etot_arr = np.empty(Nt + 1)
    snapshots = []

    for i, (U_hat, t) in enumerate(solver):
        U = np.real(ifft2(U_hat))

        mass_arr[i] = np.sum(U) * dx * dy
        emix_arr[i] = L * L / (Nx * Ny) * np.sum(F(U))
        eint_arr[i] = interface_energy_fourier(U, kappa, L, L)
        etot_arr[i] = emix_arr[i] + eint_arr[i]

        #Makes sure we only save 200 snapshots, so that the creation of the animations doesnt take to long
        if i % stride == 0 or i == Nt:
            snapshots.append((U.copy(), t))

    times = np.linspace(t0, T, Nt + 1)
    return mass_arr, emix_arr, eint_arr, etot_arr, snapshots, times
