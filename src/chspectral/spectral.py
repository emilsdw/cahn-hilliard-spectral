import numpy as np
from scipy.fft import fft2, fftfreq


def biharmonic_solver(X, Y, F, c, mean=0.0):
    """
    Solve the biharmonic equation in 2D using the spectral method.

    Parameters:
        X (ndarray): 2D array of x-coordinates.
        Y (ndarray): 2D array of y-coordinates.
        F (ndarray): 2D array representing the right-hand side of the biharmonic equation.
        c (float): Constant coefficient in the biharmonic equation.
        mean (float, optional): Desired mean value of the solution in case c = 0. Default is 0.0.

    Returns:
        U_hat (ndarray): Fourier coefficients of the solution to the biharmonic equation.
    """

    x, y = X[0, :], Y[:, 0]
    Nx, Ny = len(x), len(y)
    F_hat = fft2(np.broadcast_to(F, (Ny, Nx)))

    kx = fftfreq(Nx, d=x[1] - x[0]) * 2 * np.pi
    ky = fftfreq(Ny, d=y[1] - y[0]) * 2 * np.pi
    KX, KY = np.meshgrid(kx, ky, sparse=True)
    denominator = (KX**2 + KY**2)**2 + c
    if c == 0:
        # The PDE leaves the constant mode free. The FFT stores a sum.
        denominator[0, 0] = 1
        F_hat[0, 0] = mean * Nx * Ny
    return F_hat / denominator


def compute_N_CFL(Nx, Ny, kappa, C=2):
    """
    This function calculates the minimal number N_CLF of time steps N_t for which the scheme should be stable

    Parameters:
      Nx (int): Number of grid points in the x-direction.
      Ny (int): Number of grid points in the y-direction.
      kappa (float): Diffusion coefficient.
      C (float, optional): CFL constant (default is 2).

    Returns:
      int: The minimum number of time steps (N_CFL) required.
    """
    # Compute grid spacing
    dx, dy = 2 * np.pi / Nx, 2 * np.pi / Ny

    # Compute Fourier wave numbers for x and y directions
    kx = fftfreq(Nx, d=dx / (2 * np.pi))
    ky = fftfreq(Ny, d=dy / (2 * np.pi))

    # Create a meshgrid of Fourier wave numbers
    KX, KY = np.meshgrid(kx, ky, indexing='ij')

    # Compute squared wave numbers and then their fourth power for the biharmonic operator
    K2 = KX**2 + KY**2
    K4 = K2**2

    # Find the maximum value of K4
    k_max4 = np.max(K4)

    # Compute the maximum allowed time step from the CFL condition
    dt_max = C / (kappa * k_max4)

    # Determine the minimum number of time steps
    N_CFL = int(np.ceil(1 / dt_max))
    return N_CFL
