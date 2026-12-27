/*
 * h_ode.cpp -- the right-hand side of the h-ODE: the functions P_and_K and f that the pipeline
 * without C++ has in GreensFunction.solve_h_ode.  The h-ODE of one branch ('-' or '+';
 * B_i = B^-_i or B^+_i),
 *     d^2h_{ia}/dr^2 + P_i dh_{ia}/dr = sum_j K_ij [delta_ja + h_{ja}],
 *     P_i = 3/r + 2 d(ln B_i)/dr,   K_ij = [U_int(r)]_ij B_j(r)/B_i(r),
 * is solved as three equations, one for each of the Born orders 1, 2 and >= 3 of h in U_int,
 *     d^2h1/dr^2     + P dh1/dr     = K,
 *     d^2h2/dr^2     + P dh2/dr     = K h1,
 *     d^2h_geq3/dr^2 + P dh_geq3/dr = K (h2 + h_geq3).
 * LSODA integrates the first-order system dy/dr = f(r, y) for all partial waves of one call.  The
 * state y holds h and dh/dr of the three Born orders, Y[p, order, value or slope, i, a].  The last
 * function, solve_matrix, solves the implicit equation of a step of LSODA; in the pipeline without
 * C++ scipy's LSODA does this by itself.
 */
#include "compiled_engine.h"
#include <algorithm>
#include <cmath>

/* The six matrices [i, a] of the partial wave p in the state y: the values and the slopes of h */
struct Matrices
{
    double *h1, *dh1, *h2, *dh2, *h_geq3, *dh_geq3;             // where they begin in y

    Matrices(Array &y, int p, int N)
    {
        h1 = &y[(6 * p) * N * N];
        dh1 = &y[(6 * p + 1) * N * N];
        h2 = &y[(6 * p + 2) * N * N];
        dh2 = &y[(6 * p + 3) * N * N];
        h_geq3 = &y[(6 * p + 4) * N * N];
        dh_geq3 = &y[(6 * p + 5) * N * N];
    }
};

/* Y <- Y + c K X, with the matrix product K X */
static void add_product(int N, double c, const double *K, const double *X, double *Y)
{
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++)
            for (int a = 0; a < N; a++)
                Y[i * N + a] += c * K[i * N + j] * X[j * N + a];
}

/* U_int(r), [i, j].  Between two radii r_k and r_{k+1} of the bounce the cubic spline
 * U_int_matrix_at of Python is
 *     ((c_0 d + c_1) d + c_2) d + c_3,   d = r - r_k,
 * with the four coefficients spline_c[0..3, k, i, j] of every entry of the matrix. */
Array HOde::U_int_matrix_at(double r) const
{
    const int n_intervals = spline_r.size() - 1;
    const int k = std::upper_bound(spline_r.begin() + 1, spline_r.end() - 1, r)
                  - spline_r.begin() - 1;             // the interval that holds r
    const double d = r - spline_r[k];
    Array U_int_matrix(N * N, 0.0);
    for (int m = 0; m < 4; m++)
        for (int ij = 0; ij < N * N; ij++)
            U_int_matrix[ij] = U_int_matrix[ij] * d
                               + spline_c[(m * n_intervals + k) * N * N + ij];
    return U_int_matrix;
}

/* P_i(r), [p, i], and K_ij(r), [p, i, j] */
void HOde::P_and_K(double r)
{
    const Array U_int_matrix = U_int_matrix_at(r);
    Array dlog_bessel(n_waves), log_bessel(n_waves), log_B(n_waves * N);
    P_max = 0.0;
    for (int i = 0; i < N; i++)
    {
        const double z = kappa_i[i] * r;
        if (minus_branch)
            dlogI_and_logI(nu, z, dlog_bessel, log_bessel);
        else
            dlogK_and_logK(nu, z, dlog_bessel, log_bessel);
        /* B_i(r) is Bessel(kappa_i r)/r times a constant, so P_i = 1/r + 2 kappa_i d(ln Bessel)/dz.
           log_B is ln(r B_i(r)): r cancels in B_j/B_i */
        for (int p = 0; p < n_waves; p++)
        {
            P[p * N + i] = 1.0 / r + 2.0 * kappa_i[i] * dlog_bessel[p];
            P_max = std::max(P_max, std::fabs(P[p * N + i]));
            log_B[p * N + i] = log_bessel[p] - log_kappa_power[p * N + i];
        }
    }
    /* K_ij = [U_int(r)]_ij B_j/B_i, with B_j/B_i at most e^700, because the largest number of the
       computer is e^709 */
    for (int p = 0; p < n_waves; p++)
        for (int i = 0; i < N; i++)
            for (int j = 0; j < N; j++)
                K_matrix[(p * N + i) * N + j] = U_int_matrix[i * N + j]
                    * std::exp(std::min(log_B[p * N + j] - log_B[p * N + i], 700.0));
}

/* the right-hand side: dydr = f(r, y) */
void HOde::f(double r, Array &y, Array &dydr)
{
    P_and_K(r);
    for (int p = 0; p < n_waves; p++)
    {
        const double *K = &K_matrix[p * N * N];
        const Matrices Y(y, p, N), dY(dydr, p, N);
        for (int ia = 0; ia < N * N; ia++)               // the entry [i, a], in the row i = ia / N
        {
            const double P_i = P[p * N + ia / N];
            dY.h1[ia] = Y.dh1[ia];
            dY.h2[ia] = Y.dh2[ia];
            dY.h_geq3[ia] = Y.dh_geq3[ia];
            dY.dh1[ia] = -P_i * Y.dh1[ia] + K[ia];                       // order 1: K - P dh1/dr
            dY.dh2[ia] = -P_i * Y.dh2[ia];
            dY.dh_geq3[ia] = -P_i * Y.dh_geq3[ia];
        }
        add_product(N, 1.0, K, Y.h1, dY.dh2);                            // order 2: + K h1
        add_product(N, 1.0, K, Y.h2, dY.dh_geq3);                        // orders >= 3: + K h2
        add_product(N, 1.0, K, Y.h_geq3, dY.dh_geq3);                    //              + K h_geq3
    }
}

/* The linear equations M X = B with N x N matrices, solved by elimination: a multiple of the row k
 * is subtracted from every other row, for one k after the other, until M is diagonal.  X is written
 * over B. */
static void solve_linear_equations(int N, Array &M, double *B)
{
    for (int k = 0; k < N; k++)
        for (int i = 0; i < N; i++)
            if (i != k)
            {
                const double factor = M[i * N + k] / M[k * N + k];
                for (int j = 0; j < N; j++)
                {
                    M[i * N + j] -= factor * M[k * N + j];
                    B[i * N + j] -= factor * B[k * N + j];
                }
            }
    for (int i = 0; i < N; i++)
        for (int a = 0; a < N; a++)
            B[i * N + a] /= M[i * N + i];
}

/* The implicit equation of a step of LSODA (correct in lsoda.cpp): the state x that obeys
 *     x - c J x = b,   J = df/dy,
 * written over b; the length c is a part of the step.  For the value x_h and the slope x_dh of one
 * Born order these are the equations
 *     x_h  - c x_dh                     = b_h,
 *     x_dh + c P x_dh - c K x_h_right   = b_dh,
 * where h_right is the h on the right-hand side of this order: nothing for order 1, h1 for order 2
 * and h2 + h_geq3 for the orders >= 3.  The first equation gives x_h = b_h + c x_dh, and then the
 * second one gives the slopes of one order after the other, with D_i = 1 + c P_i,
 *     order 1:      D x_dh1     = b_dh1,
 *     order 2:      D x_dh2     = b_dh2 + c K x_h1,
 *     orders >= 3:  M x_dh_geq3 = b_dh_geq3 + c K (x_h2 + b_h_geq3),   M = D - c^2 K.
 * P and K are those of the last radius of f.  c and P_i have the same sign, positive for the - and
 * negative for the + branch, so that no D_i is smaller than 1.  c^2 U_int is much smaller than 1,
 * so that M can always be inverted. */
void HOde::solve_matrix(double c, Array &b)
{
    Array D(N), M(N * N);
    for (int p = 0; p < n_waves; p++)
    {
        const double *K = &K_matrix[p * N * N];
        const Matrices x(b, p, N);
        for (int i = 0; i < N; i++)
        {
            D[i] = 1.0 + c * P[p * N + i];
            for (int j = 0; j < N; j++)
                M[i * N + j] = (i == j ? D[i] : 0.0) - c * c * K[i * N + j];
        }
        for (int ia = 0; ia < N * N; ia++)                               // order 1
        {
            x.dh1[ia] /= D[ia / N];
            x.h1[ia] += c * x.dh1[ia];
        }
        add_product(N, c, K, x.h1, x.dh2);                               // order 2
        for (int ia = 0; ia < N * N; ia++)
        {
            x.dh2[ia] /= D[ia / N];
            x.h2[ia] += c * x.dh2[ia];
        }
        add_product(N, c, K, x.h2, x.dh_geq3);                           // orders >= 3
        add_product(N, c, K, x.h_geq3, x.dh_geq3);
        solve_linear_equations(N, M, x.dh_geq3);
        for (int ia = 0; ia < N * N; ia++)
            x.h_geq3[ia] += c * x.dh_geq3[ia];
    }
}
