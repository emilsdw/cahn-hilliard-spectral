import numpy as np
from scipy.fft import fft2, fftfreq, ifft2


def stability_function(theta, z):
    return (1 + (1 - theta) * z) / (1 - theta * z)


def transient_biharmonic_solver(*, kappa,
                               X, Y, U0,
                               t0, T, Nt,
                               theta=0.5,
                               g=None):
    """
    Solve the transient biharmonic equation using an IMEX time stepping scheme in Fourier space.


    Parameters:
      kappa (float): Constant in the biharmonic operator.
      X (ndarray): 2D array of x coordinates (meshgrid).
      Y (ndarray): 2D array of y coordinates (meshgrid).
      U0 (ndarray): Initial condition array.
      t0 (float): Initial time.
      T (float): Final time.
      Nt (int): Number of time steps.
      theta (float): Time-stepping parameter (default 0.5).
      g (callable, optional): Function g(X, Y, t) for the source term; if None, g is assumed zero.

    Yields:
      tuple: (U_hat, t) where U_hat is the Fourier transform of the solution at time t.
    """
    # Extract grid data and determine number of grid points
    x, y = X[0, :], Y[:, 0]
    Nx, Ny = len(x), len(y)
    if Nx < 2 or Ny < 2:
        raise ValueError("Grids must have at least two points in each space direction!")

    # Compute spatial sampling sizes
    dx, dy = x[1] - x[0], y[1] - y[0]

    # Compute Fourier wave numbers in x and y directions
    kx = fftfreq(Nx, d=dx/(2*np.pi))
    ky = fftfreq(Ny, d=dy/(2*np.pi))
    KX, KY = np.meshgrid(kx, ky, sparse=True)

    # Compute wavenumber for the biharmonic operator in Fourier space
    K2 = KX**2 + KY**2

    # Set up time stepping parameters
    t = t0
    dt = (T - t0) / Nt

    # Compute initial condition in Fourier space
    U_hat = fft2(np.broadcast_to(U0, (Ny, Nx)))

    # Compute Fourier transform of source term at initial time if provided
    G_hat_old = fft2(np.broadcast_to(g(X, Y, t), (Ny, Nx))) if g is not None else 0

    # Yield initial solution before starting time stepping
    yield (U_hat, t)


    for _ in range(Nt):
        # Compute source term Fourier transform at t + dt if source term is provided
        if g is not None:
            G_hat = fft2(np.broadcast_to(g(X, Y, t + dt), (Ny, Nx)))
        else:
            G_hat = 0

        # Update U_hat using the IMEX theta method in Fourier space
        U_hat = (U_hat * (1 - dt * (1 - theta) * kappa * K2**2) +
                  dt * (theta * G_hat + (1 - theta) * G_hat_old)) / (1 + dt * theta * kappa * K2**2)

        # Advance time and update stored source term
        t += dt
        G_hat_old = G_hat


        yield U_hat, t


def cahn_hilliard_backward_euler(*,
        kappa,
        X, Y, U0,
        t0, T, Nt,
        g,
        alpha=1.5):
    """
    Implements the Cahn-Hilliard equation solver using the backward Euler method
    with a IMEX splitting approach.

    Parameters:
    -----------
    kappa : float
        Diffusion coefficient for the biharmonic operator.
    X : ndarray
        2D array representing the x-coordinates of the grid.
    Y : ndarray
        2D array representing the y-coordinates of the grid.
    U0 : ndarray
        Initial condition for the solution.
    t0 : float
        Initial time.
    T : float
        Final time.
    Nt : int
        Number of time steps.
    g : callable or None
        Source term as a function of (X, Y, t). If None, no source term is applied.
    alpha : float, optional
        IMEX splitting parameter. Default is 1.5.

    Yields:
    -------
    tuple: A tuple containing the discrete Fourier transform of U at t, and the
    current time t.
    """

    # Grid setup
    x, y = X[0, :], Y[:, 0]
    Nx, Ny = len(x), len(y)
    dx, dy = x[1] - x[0], y[1] - y[0]

    # Fourier wave numbers
    kx = fftfreq(Nx, d=dx / (2 * np.pi))
    ky = fftfreq(Ny, d=dy / (2 * np.pi))
    KX, KY = np.meshgrid(kx, ky, sparse=True)
    K2 = KX**2 + KY**2
    K4 = K2**2

    dt = (T - t0) / Nt
    t = t0

    # Initial data in Fourier space
    U_hat = fft2(np.broadcast_to(U0, (Ny, Nx)))
    yield U_hat, t


    for _ in range(Nt):

        # Current solution in real space
        U = np.real(ifft2(U_hat))

        # Explicit nonlinear term in real space
        f_U = U**3 - (1 + alpha) * U
        f_hat = fft2(f_U)

        # Source term
        G_hat = fft2(np.broadcast_to(g(X, Y, t + dt), (Ny, Nx))) if g is not None else 0


        numerator = U_hat + dt * (-K2 * f_hat + G_hat)
        denominator = 1 + dt * (alpha * K2 + kappa * K4)
        U_hat = numerator / denominator

        # Advance time
        t += dt

        yield U_hat, t


def cahn_hilliard_imex_song(*,
                            kappa, X, Y, U0,
                            t0, T, Nt,
                            g, coeffs,
                            alpha=1.5):
    """
    3-stage IMEX Runge-Kutta solver for the Cahn-Hilliard equation.

    This function solves the Cahn-Hilliard equation in Fourier space using a 3-stage IMEX Runge-Kutta scheme.
    It advances the solution from t0 to T using Nt time steps. An optional source term g can be provided. The solver uses the provided coefficients (coeffs) for the IMEX scheme.

    Parameters:
      kappa (float): Diffusion coefficient
      X (ndarray): 2D meshgrid of x-values.
      Y (ndarray): 2D meshgrid of y-values.
      U0 (ndarray): Initial condition array.
      t0 (float): Initial time.
      T (float): Final time.
      Nt (int): Number of time steps.
      g (callable or None): Function g(X, Y, t) representing the source term; if None, g is taken as 0.
      coeffs (dict): Dictionary of coefficients for the Runge-Kutta stages.
      alpha (float, optional): Parameter for the nonlinear term (default is 1.5).

    Yields:
      tuple: (U_hat, t) where U_hat is the Fourier transform of the solution at time t.
    """
    # Extract spatial grid and compute grid sizes
    x, y = X[0, :], Y[:, 0]
    Nx, Ny = len(x), len(y)
    dx, dy = x[1] - x[0], y[1] - y[0]

    # Compute Fourier wave numbers for x and y
    kx = fftfreq(Nx, d=dx / (2 * np.pi))
    ky = fftfreq(Ny, d=dy / (2 * np.pi))
    KX, KY = np.meshgrid(kx, ky, sparse=True)

    # Precompute K^2 and K^4 for efficiency
    K2 = KX**2 + KY**2
    K4 = K2**2

    # Time stepping: compute dt and initialize time t
    dt = (T - t0) / Nt
    t = t0

    # Compute the initial condition in Fourier space
    U = np.broadcast_to(U0, (Ny, Nx)).copy()
    U_hat = fft2(U)
    yield U_hat, t

    # Time-stepping loop
    for _ in range(Nt):
        # Store the current Fourier transform of U
        U_hat_0 = fft2(U)

        # Compute the source term in Fourier space at half time step if provided
        if g is not None:
            G_half = g(X, Y, t + dt / 2)
            G_half_hat = fft2(np.broadcast_to(G_half, (Ny, Nx)))
        else:
            G_half_hat = 0

        # Stage 1: Compute nonlinear term and update intermediate solution U1
        fU = U**3 - (1 + alpha) * U
        N1_hat = -K2 * fft2(fU)
        denominator_1 = 1 + dt * (kappa * K4 + alpha * K2)
        RHS1 = U_hat_0 + dt * (N1_hat + G_half_hat)
        U1_hat = RHS1 / denominator_1
        U1 = np.real(ifft2(U1_hat))

        # Stage 2: Update to second intermediate solution U2 using U1_hat
        fU1 = U1**3 - (1 + alpha) * U1
        N2_hat = -K2 * fft2(fU1)
        RHS2 = (coeffs['alpha10'] * U_hat_0 + coeffs['alpha11'] * U1_hat +
                dt * coeffs['beta1'] * (N2_hat + G_half_hat))
        denominator_2 = 1 + dt * coeffs['beta1'] * (kappa * K4 + alpha * K2)
        U2_hat = RHS2 / denominator_2
        U2 = np.real(ifft2(U2_hat))

        # Stage 3: Final update for U_hat using U2_hat
        fU2 = U2**3 - (1 + alpha) * U2
        N3_hat = -K2 * fft2(fU2)
        RHS3 = (coeffs['alpha20'] * U_hat_0 + coeffs['alpha21'] * U1_hat +
                coeffs['alpha22'] * U2_hat +
                dt * coeffs['beta2'] * (N3_hat + G_half_hat))
        denominator_3 = 1 + dt * coeffs['beta2'] * (kappa * K4 + alpha * K2)
        U_hat = RHS3 / denominator_3


        U = np.real(ifft2(U_hat))


        t += dt
        yield U_hat, t


def compute_eoc_time_dependent(*,
                               solver_fn,
                               kappa, u_ex, U0, g,
                               X, Y, t0, T, Nt_list,
                               solver_args=None):
    """
    Compute the experimental order of convergence (EOC) for a time-dependent PDE solver.


    Parameters:
      solver_fn (callable): PDE solver function (e.g., transient_biharmonic_solver).
      kappa (float): Diffusion coefficient.
      u_ex (callable): Exact solution function, u_ex(x, y, t).
      U0 (ndarray): Initial condition array.
      g (callable): Source function, g(x, y, t).
      X, Y (ndarray): Spatial meshgrids.
      t0 (float): Initial time.
      T (float): Final time.
      Nt_list (list of int): List of time step counts to test.
      solver_args (dict, optional): Extra keyword arguments for solver_fn.

    Returns:
      tuple: (errs_Nt, eocs)
          errs_Nt (ndarray): Array of maximum errors.
          eocs (ndarray): Estimated orders of convergence per time step
    """
    errs_Nt = []  # List to store the maximum error for each Nt value
    solver_args = solver_args or {}  # Use provided solver_args or an empty dict if None

    for Nt in Nt_list:
        # Run the solver with current number of time steps
        U_list = solver_fn(
            kappa=kappa, X=X, Y=Y, U0=U0,
            t0=t0, T=T, Nt=Nt,
            g=g, **solver_args
        )

        max_err = 0  # Initialize max error for this run
        for U_hat, t in U_list:
            U = np.real(ifft2(U_hat))          # Convert Fourier space solution back to physical space
            U_exact = u_ex(X, Y, t)              # Evaluate exact solution at current time
            err = np.abs(U - U_exact)            # Compute absolute error
            if not np.all(np.isfinite(err)):
                max_err = np.inf
                break
            max_err = max(max_err, np.max(err))  # Update max error (maximum norm)

        errs_Nt.append(max_err)  # Store error for current Nt

    Nt_array = np.array(Nt_list)
    errs_Nt = np.array(errs_Nt)
    # An order requires two positive, finite errors.
    finite = np.isfinite(errs_Nt) & (errs_Nt > 0)
    pairs = np.flatnonzero(finite[1:] & finite[:-1]) + 1
    eocs = np.full(errs_Nt.shape, np.nan)
    eocs[pairs] = ((np.log(errs_Nt[pairs - 1]) - np.log(errs_Nt[pairs])) /
                   np.log(Nt_array[pairs] / Nt_array[pairs - 1]))
    return errs_Nt, eocs
