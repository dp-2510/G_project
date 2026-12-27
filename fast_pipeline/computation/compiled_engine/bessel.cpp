/*
 * bessel.cpp -- the functions dlogI_and_logI and dlogK_and_logK of
 * fv_analytic_toolbox_vgeneral_phi_v2.py in C++: the Bessel functions I_nu(z) and K_nu(z) of the
 * free modefunctions, z = kappa_i r, for all partial waves of one solve.
 *
 * These waves are neighbors: the orders nu, nu + 1, nu + 2, ... at the same z.  scipy's Bessel
 * functions, which would take most of the computing time, are called only for K_nu of the first
 * wave and for I_nu of the first and the last wave.  The recurrence relations
 *     I_{nu-1} - I_{nu+1} = (2 nu/z) I_nu,        K_{nu+1} - K_{nu-1} = (2 nu/z) K_nu,
 * divided by I_nu and by K_nu, give the ratios of neighboring orders of all other waves,
 *     I_nu/I_{nu-1} = 1/(2 nu/z + I_{nu+1}/I_nu)      from the highest order down,
 *     K_nu/K_{nu+1} = 1/(2 nu/z + K_{nu-1}/K_nu)      from the lowest order up.
 * In these directions the error of the first ratio shrinks from order to order.  The logarithms of
 * the ratios, added up from the lowest order, give ln I_nu and ln K_nu of the other waves.
 */
#include "compiled_engine.h"
#include <cmath>

/* scipy's ive(nu, z) = exp(-z) I_nu(z) and kve(nu, z) = exp(z) K_nu(z), handed over by Python;
 * their third argument has no meaning here and is always 0 */
typedef double (*BesselFunction)(double nu, double z, int);
static BesselFunction ive, kve;

extern "C" void set_bessel_functions(void *scipy_ive, void *scipy_kve)
{
    ive = (BesselFunction)scipy_ive;
    kve = (BesselFunction)scipy_kve;
}

/* One order nu with the formulas of the Python code: ratio = I_{nu+1}(z)/I_nu(z) and ln I_nu(z).
 * Where z is much smaller than nu, ive falls to 0 and the uniform expansion takes over. */
static void ratio_and_logI(double nu, double z, double &ratio, double &logI)
{
    const double I_nu = ive(nu, z, 0), I_nu_plus_1 = ive(nu + 1.0, z, 0);
    const double t = std::hypot(nu, z), eta = t + nu * std::log(z / (nu + t));
    ratio = I_nu_plus_1 > 0.0 ? I_nu_plus_1 / I_nu : z / (nu + t) - z / (2.0 * t * t);
    logI = I_nu > 0.0 ? std::log(I_nu) + z : eta - 0.5 * std::log(2.0 * M_PI * t);
}

/* The same for ratio = K_{nu-1}(z)/K_nu(z) and ln K_nu(z), where kve rises to infinity. */
static void ratio_and_logK(double nu, double z, double &ratio, double &logK)
{
    const double K_nu = kve(nu, z, 0), K_nu_minus_1 = kve(nu - 1.0, z, 0);
    const double t = std::hypot(nu, z), eta = t + nu * std::log(z / (nu + t));
    ratio = K_nu < INFINITY ? K_nu_minus_1 / K_nu : z / (nu + t) + z / (2.0 * t * t);
    logK = K_nu < INFINITY ? std::log(K_nu) - z : -eta + 0.5 * std::log(M_PI / (2.0 * t));
}

/* d ln I_nu/dz = nu/z + I_{nu+1}(z)/I_nu(z) and ln I_nu(z) of the orders nu[p] */
void dlogI_and_logI(const Array &nu, double z, Array &dlogI, Array &logI)
{
    const int last = nu.size() - 1;
    Array ratio(last + 1);                                      // I_{nu+1}/I_nu
    ratio_and_logI(nu[last], z, ratio[last], logI[last]);
    ratio_and_logI(nu[0], z, ratio[0], logI[0]);
    for (int p = last; p > 0; p--)
        ratio[p - 1] = 1.0 / (2.0 * nu[p] / z + ratio[p]);
    for (int p = 1; p <= last; p++)
        logI[p] = logI[p - 1] + std::log(ratio[p - 1]);
    for (int p = 0; p <= last; p++)
        dlogI[p] = nu[p] / z + ratio[p];
}

/* d ln K_nu/dz = -nu/z - K_{nu-1}(z)/K_nu(z) and ln K_nu(z) of the orders nu[p] */
void dlogK_and_logK(const Array &nu, double z, Array &dlogK, Array &logK)
{
    const int last = nu.size() - 1;
    Array ratio(last + 1);                                      // K_{nu-1}/K_nu
    ratio_and_logK(nu[0], z, ratio[0], logK[0]);
    for (int p = 1; p <= last; p++)
        ratio[p] = 1.0 / (2.0 * nu[p - 1] / z + ratio[p - 1]);
    for (int p = 1; p <= last; p++)
        logK[p] = logK[p - 1] - std::log(ratio[p]);
    for (int p = 0; p <= last; p++)
        dlogK[p] = -nu[p] / z - ratio[p];
}
