import numpy as np
from scipy.fft import fft2, fftfreq


def F(u):
    """
    Mixing energy density function F(u) = 1/4 * (u^2 - 1)^2.

    Parameters:
      u (ndarray): Concentration field.

    Returns:
      ndarray: mixing energy values.
    """
    return 1/4 * (u**2 - 1)**2


def interface_energy_fourier(U, kappa, Lx, Ly):
    """
    Computes the interface energy using Fourier-based derivatives.

    Parameters:
      U : 2D array (real space)
      kappa : float
      Lx, Ly : domain lengths in x and y

    Returns:
      float: Interface energy
    """
    Ny, Nx = U.shape
    dx = Lx / Nx
    dy = Ly / Ny

    kx = fftfreq(Nx, d=dx / (2 * np.pi))
    ky = fftfreq(Ny, d=dy / (2 * np.pi))
    KX, KY = np.meshgrid(kx, ky, sparse=True)
    U_hat = fft2(U)

    # Parseval's identity includes modes at the Nyquist frequency.
    grad_squared = (KX**2 + KY**2) * np.abs(U_hat)**2
    return kappa / 2 * Lx * Ly / (Nx * Ny)**2 * np.sum(grad_squared)
