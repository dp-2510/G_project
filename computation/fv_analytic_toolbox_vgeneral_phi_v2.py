"""fv_analytic_toolbox_vgeneral_phi_v2.py -- the modified Bessel functions of the free
modefunctions, with nu = n + 1 and z = kappa_i r: I_nu(z) of B^-_i, regular at r = 0, and K_nu(z)
of B^+_i, decaying at r -> inf.  Below: their logarithms, their logarithmic derivatives and the
product I_nu K_nu.

scipy computes the scaled values ive = exp(-z) I_nu(z) and kve = exp(+z) K_nu(z).  At the
innermost radii of the high partial waves they leave the range of the computer's numbers: ive
falls to 0, kve rises to inf.  There the uniform expansion for large order (DLMF 10.41) takes
over, with t = sqrt(nu^2 + z^2) and eta = t + nu ln(z/(nu + t)):
    I_nu ~ e^eta/sqrt(2 pi t),       d ln I_nu/dz ~  t/z - z/(2 t^2),
    K_nu ~ e^-eta sqrt(pi/(2 t)),    d ln K_nu/dz ~ -t/z - z/(2 t^2),    I_nu K_nu ~ 1/(2 t).
"""
import numpy as np
from scipy.special import ive, kve


def IK_prod_fv(nu, z):
    """I_nu(z) K_nu(z)."""
    with np.errstate(all='ignore'):                           # no warning for 0 times inf
        IK = ive(nu, z) * kve(nu, z)
    return np.where(np.isfinite(IK) & (IK > 0.0), IK, 0.5 / np.hypot(nu, z))


def dlogI_and_logI(nu, z):
    """(d ln I_nu/dz, ln I_nu), with d ln I_nu/dz = nu/z + I_{nu+1}(z)/I_nu(z)."""
    I_nu, I_nu_plus_1 = ive(nu, z), ive(nu + 1, z)
    t = np.hypot(nu, z)                                       # sqrt(nu^2 + z^2)
    eta = t + nu * np.log(z / (nu + t))
    with np.errstate(all='ignore'):                           # no warnings where ive is 0
        ratio = np.where(I_nu_plus_1 > 0.0, I_nu_plus_1 / I_nu, z / (nu + t) - z / (2.0 * t**2))
        logI = np.where(I_nu > 0.0, np.log(I_nu) + z, eta - 0.5 * np.log(2.0 * np.pi * t))
    return nu / z + ratio, logI


def dlogK_and_logK(nu, z):
    """(d ln K_nu/dz, ln K_nu), with d ln K_nu/dz = -nu/z - K_{nu-1}(z)/K_nu(z)."""
    K_nu, K_nu_minus_1 = kve(nu, z), kve(nu - 1, z)
    t = np.hypot(nu, z)                                       # sqrt(nu^2 + z^2)
    eta = t + nu * np.log(z / (nu + t))
    with np.errstate(all='ignore'):                           # no warnings where kve is inf
        ratio = np.where(K_nu < np.inf, K_nu_minus_1 / K_nu, z / (nu + t) + z / (2.0 * t**2))
        logK = np.where(K_nu < np.inf, np.log(K_nu) - z, -eta + 0.5 * np.log(np.pi / (2.0 * t)))
    return -nu / z - ratio, logK
