/*
 * compiled_engine.h -- the h-ODE of greens_function_vgeneral_phi_v2.py, solved in C++: what the
 * three files of this folder share.
 *     bessel.cpp   the Bessel functions I_nu and K_nu of the free modefunctions
 *     h_ode.cpp    the h-ODE as a first-order system: its right-hand side f(r, y) = dy/dr
 *     lsoda.cpp    the solver LSODA, and lsoda_h_ode, the function that Python calls
 *
 * The indices are those of the Python code: p counts the partial waves n that are solved together,
 * i and j the N field components, a the basisfunctions; nu = n + 1, kappa_i = sqrt(m_i^2 + s2).
 * An array with several indices is one long row of numbers in which the last index runs fastest:
 *     P[p, i] is the entry p N + i of P,  K_matrix[p, i, j] the entry (p N + i) N + j of K_matrix.
 *
 * To read the lines of C++:
 *     for (int i = 0; i < N; i++)    i = 0, 1, ..., N - 1, one after the other
 *     x += y,   x *= y               y is added to x,   x is multiplied by y;   -=, /= likewise
 *     k--,   --k                     k is lowered by 1
 *     a ? b : c                      b if a is true, otherwise c
 *     !a,   a && b,   a || b         not a,   a and b,   a or b
 *     double, int, bool              a number, a whole number (5 / 2 is 2), true or false
 *     std::log, std::sqrt, ...       the usual functions
 *     void                           in front of a function: it returns nothing
 *     struct                         numbers and functions that belong together: a class of Python
 *     Array &y,   double *y          the array itself, not a copy: a function may write its result
 *                                    into it, unless const forbids it
 *     &y[k]                          the part of the array y that begins at its entry k
 *     HOde::f                        the function f of the struct HOde
 *     static,   extern "C"           used in this file only,   called by Python
 */
#pragma once
#include <vector>

typedef std::vector<double> Array;                   // a row of numbers

/* ---- bessel.cpp ---- */
void dlogI_and_logI(const Array &nu, double z, Array &dlogI, Array &logI);
void dlogK_and_logK(const Array &nu, double z, Array &dlogK, Array &logK);

/* ---- h_ode.cpp: the h-ODE of one branch for all partial waves of one solve ---- */
struct HOde
{
    bool minus_branch;                               // true: the - branch, false: the + branch
    int n_waves, N;
    Array nu, kappa_i, log_kappa_power;              // [p], [i], [p, i]
    Array spline_r, spline_c;                        // the cubic spline of U_int (U_int_matrix_at)
    Array P, K_matrix;                               // [p, i], [p, i, j] at the last radius of f
    double P_max;                                    // the largest |P_i| there

    Array U_int_matrix_at(double r) const;           // U_int(r)
    void P_and_K(double r);                          // computes P, K_matrix and P_max
    void f(double r, Array &y, Array &dydr);         // the right-hand side, dydr = f(r, y)
    void solve_matrix(double c, Array &b);           // the implicit equation of a step of LSODA
};
