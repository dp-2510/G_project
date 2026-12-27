/*
 * lsoda.cpp -- the solver LSODA, which scipy's solve_ivp runs with method='LSODA', reduced to the
 * h-ODE, and lsoda_h_ode, the function that Python calls.
 *
 * The authors of LSODA: Linda R. Petzold and Alan C. Hindmarsh (the original in Fortran, a part of
 * ODEPACK), Hon Wah Tam and Heng Li (the version in C), Dilawar Singh (the version in C++, package
 * libsoda) and Nicholas Wogan (package numbalsoda).  This file is adapted from the C++ version in
 * numbalsoda; its licenses are in LICENSE_numbalsoda_LSODA.txt.
 *
 * LSODA knows the solution at the radius r that it has reached through its Taylor series,
 *     history[j] = step^j/j! d^jy/dr^j,   j = 0 ... order.
 * The step is positive for the - branch and negative for the + branch.  One step:
 *     1. predict   the Taylor series is evaluated at r + step;
 *     2. correct   l_j e is added to history[j], with the numbers l_j of the method and the
 *                  correction e for which y obeys dy/dr = f(r, y) at the new radius;
 *     3. test      the error of the step, which is proportional to e, has to be smaller than the
 *                  allowed error, rtol |y_k| + atol for every number y_k of the state;
 *     4. choose    the method, the order and the length of the next step.
 * There are two methods, Adams (orders 1 to 12) and BDF (orders 1 to 5).  Where |P| is large the
 * h-ODE is stiff: there Adams' method is stable for short steps only, BDF for long steps, too.
 * The numbers that steer the choices (1.1, 1.2, 20, ...) are those of ODEPACK.
 *
 * Two things are simpler than for a general f.  The f of the h-ODE is linear in y, so that the
 * correction e is the solution of linear equations (HOde::solve_matrix) and needs no iteration;
 * and how stiff it is need not be estimated, the largest |P_i| is known.
 */
#include "compiled_engine.h"
#include <algorithm>
#include <cmath>

/* The numbers of one method for every order q: l[q][j] are the l_j of step 2, and the error of a
 * step is |e|/error[q][1]; error[q][0] and error[q][2] belong to the estimates of the error that
 * the step would have had with the order q - 1 and q + 1. */
struct Method
{
    int order_max;
    double l[13][13], error[13][3];
};

/* Adams: sum_j l_j x^j = Int_{-1}^{x} p(t) dt/(q-1)!  with  p(t) = (t+1)(t+2)...(t+q-1), and
 * 1/error[q][1] = Int_{-1}^{0} (-t) p(t) dt/q! */
static Method adams_method()
{
    Method m = {12, {}, {}};
    double p[13] = {1.0}, factorial_inv = 1.0;        // the coefficients of p; 1/q!
    m.l[1][0] = m.l[1][1] = 1.0;
    m.error[1][1] = 2.0;
    m.error[2][0] = 1.0;
    for (int q = 2; q <= 12; q++)
    {
        for (int k = q - 1; k >= 1; k--)              // p <- p (t + q - 1)
            p[k] = p[k - 1] + (q - 1) * p[k];
        p[0] *= q - 1;
        double integral_p = p[0], integral_tp = p[0] / 2.0, sign = 1.0;
        for (int k = 1; k < q; k++)                   // Int_{-1}^0 dt of p(t) and of -t p(t)
        {
            sign = -sign;
            integral_p += sign * p[k] / (k + 1);
            integral_tp += sign * p[k] / (k + 2);
        }
        m.l[q][0] = integral_p * factorial_inv;       // here still 1/(q-1)!
        m.l[q][1] = 1.0;
        for (int k = 1; k < q; k++)
            m.l[q][k + 1] = factorial_inv * p[k] / (k + 1);
        factorial_inv /= q;
        m.error[q][1] = m.error[q - 1][2] = 1.0 / (factorial_inv * integral_tp);
        if (q < 12)
            m.error[q + 1][0] = m.error[q][1] * factorial_inv / (q + 1);
    }
    return m;
}

/* BDF: sum_j l_j x^j = (x+1)(x+2)...(x+q)/(q! (1 + 1/2 + ... + 1/q)) */
static Method bdf_method()
{
    Method m = {5, {}, {}};
    double p[13] = {1.0}, factorial_inv = 1.0;        // the coefficients of (x+1)...(x+q); 1/(q-1)!
    for (int q = 1; q <= 5; q++)
    {
        for (int k = q; k >= 1; k--)                  // p <- p (x + q)
            p[k] = p[k - 1] + q * p[k];
        p[0] *= q;
        for (int k = 0; k <= q; k++)
            m.l[q][k] = p[k] / p[1];
        m.error[q][0] = factorial_inv;
        m.error[q][1] = (q + 1) / m.l[q][0];
        m.error[q][2] = (q + 2) / m.l[q][0];
        factorial_inv /= q;
    }
    return m;
}

static const Method METHODS[2] = {adams_method(), bdf_method()};              // METHODS[stiff]

/* Adams' method of order q is stable for |step| P_max < ADAMS_STABILITY[q]: P_max, the largest
 * |P_i|, is the rate at which a disturbance of a slope dh/dr dies out */
static const double ADAMS_STABILITY[13] = {0.0, 0.5, 0.575, 0.55, 0.45, 0.35, 0.25, 0.2, 0.15,
                                           0.1, 0.075, 0.05, 0.025};

struct Lsoda
{
    HOde &h_ode;
    const int n_unknowns;                             // the length of the state y
    double r;                                         // the radius that is reached
    const double r_end, rtol, atol, max_step;         // r_end: the last radius

    std::vector<Array> history = std::vector<Array>(13, Array(n_unknowns, 0.0));  // j = 0 ... 12
    double step = 0.0;
    int order = 1;
    bool stiff = false;                               // the method: false Adams, true BDF

    Array dydr = Array(n_unknowns), correction = dydr, correction_before = dydr;
    Array weight = Array(n_unknowns, 1.0 / atol);     // 1/(rtol |y_k| + atol); at first y = 0
    int steps_to_order_choice = 2, steps_to_method_choice = 20;
    double growth_max = 1e4;                          // the largest factor of the next change
    bool step_limited_by_stability = false;

    /* max_k |v_k|/(rtol |y_k| + atol): v in units of the allowed error */
    double norm(const Array &v) const
    {
        double largest = 0.0;
        for (int k = 0; k < n_unknowns; k++)
            largest = std::max(largest, std::fabs(v[k]) * weight[k]);
        return largest;
    }

    /* the Taylor series at the first radius, where y = 0, and LSODA's guess of the first step */
    void first_step()
    {
        h_ode.f(r, history[0], history[1]);
        const double r_max = std::max(r, r_end), norm_f = norm(history[1]);
        step = 1.0 / std::sqrt(1.0 / (rtol * r_max * r_max) + rtol * norm_f * norm_f);
        step = std::min({step, std::fabs(r_end - r), max_step});
        if (r_end < r)
            step = -step;
        for (int k = 0; k < n_unknowns; k++)
            history[1][k] *= step;
    }

    /* 1. direction = 1: the Taylor series at r becomes the one at r + step (Pascal's triangle);
     *    direction = -1: back again */
    void shift_history(double direction)
    {
        for (int j = order - 1; j >= 0; j--)
            for (int m = j; m < order; m++)
                for (int k = 0; k < n_unknowns; k++)
                    history[m][k] += direction * history[m + 1][k];
    }

    /* 2. The corrected series has y = history[0] + l_0 e and step dy/dr = history[1] + e.  Because
     *    f is linear in y, with J = df/dy, the equation dy/dr = f(r, y) becomes
     *        e - l_0 step J e = step f(r, history[0]) - history[1] */
    void correct()
    {
        h_ode.f(r, history[0], dydr);
        for (int k = 0; k < n_unknowns; k++)
            correction[k] = step * dydr[k] - history[1][k];
        h_ode.solve_matrix(METHODS[stiff].l[order][0] * step, correction);
    }

    /* Adams' method of order q is stable if the step is multiplied by at most this factor. */
    double stability_limit(int q) const
    {
        return ADAMS_STABILITY[q] / (std::fabs(step) * h_ode.P_max);
    }

    /* The factor by which the next step may be longer than the last one, with BDF (bdf = true) or
     * Adams and the order q.  error: the error of the last step with them; it goes like step^(q+1)
     * and has to stay below 1.  safety: a number somewhat larger than 1. */
    double step_factor(bool bdf, int q, double error, double safety) const
    {
        const double factor = 1.0 / (safety * (std::pow(error, 1.0 / (q + 1)) + 1e-6));
        return bdf ? factor : std::min(factor, stability_limit(q));
    }

    /* the step multiplied by factor, within its limits; history[j] is proportional to step^j */
    void change_step(double factor)
    {
        factor = std::min({factor, growth_max, max_step / std::fabs(step)});
        step_limited_by_stability = !stiff && factor >= stability_limit(order);
        if (step_limited_by_stability)
            factor = stability_limit(order);
        double power = 1.0;
        for (int j = 1; j <= order; j++)
        {
            power *= factor;
            for (int k = 0; k < n_unknowns; k++)
                history[j][k] *= power;
        }
        step *= factor;
        steps_to_order_choice = order + 1;
        growth_max = 10.0;
    }

    /* 4. The order q - 1, q or q + 1 (q: the present one) that allows the longest step.  After an
     *    accepted step (n_failures = 0) the step is only changed if it can grow by more than 10
     *    percent, or if Adams' method would become unstable. */
    void choose_order(double error, int n_failures)
    {
        const Method &method = METHODS[stiff];
        const int q = order;
        double factor = step_factor(stiff, q, error, 1.2);
        if (q > 1)
        {
            const double error_lower = norm(history[q]) / method.error[q][0];
            const double factor_lower = step_factor(stiff, q - 1, error_lower, 1.3);
            if (factor_lower > factor)
            {
                factor = factor_lower;
                order = q - 1;
            }
        }
        if (q < method.order_max && n_failures == 0)
        {
            Array difference = correction;
            for (int k = 0; k < n_unknowns; k++)
                difference[k] -= correction_before[k];
            const double error_higher = norm(difference) / method.error[q][2];
            const double factor_higher = step_factor(stiff, q + 1, error_higher, 1.4);
            if (factor_higher > factor)
            {
                factor = factor_higher;
                order = q + 1;
                for (int k = 0; k < n_unknowns; k++)  // the next term of the Taylor series
                    history[order][k] = correction[k] * method.l[q][q] / (q + 1);
            }
        }
        if (n_failures == 0 && factor < 1.1 && (stiff || factor < stability_limit(order)))
        {
            order = q;
            steps_to_order_choice = 3;
            return;
        }
        if (n_failures > 0)
            factor = std::min(factor, n_failures == 1 ? 1.0 : 0.2);
        change_step(factor);
    }

    /* 4. The other method, if it allows longer steps: from Adams to BDF where the steps could be
     *    five times longer, back to Adams where they would not be shorter.  Returns true after a
     *    change of the method. */
    bool choose_method(double error)
    {
        const int q = order;
        if (q > 5)
            return false;                             // BDF has the orders 1 to 5 only
        /* the error that the last step has had, or would have had, with either method */
        const double constant_adams = METHODS[0].error[q][1] * METHODS[0].l[q][q];
        const double constant_bdf = METHODS[1].error[q][1] * METHODS[1].l[q][q];
        const double error_adams = stiff ? error * constant_bdf / constant_adams : error;
        const double error_bdf = stiff ? error : error * constant_adams / constant_bdf;
        const double factor_adams = step_factor(false, q, error_adams, 1.2);
        double factor_bdf = step_factor(true, q, error_bdf, 1.2);
        if (stiff && factor_adams < factor_bdf)
            return false;
        if (!stiff)
        {
            /* an error that is hardly more than round-off says nothing about the steps of BDF: then
               BDF is tried with twice the step, if it is the stability that limits Adams' steps */
            const bool only_round_off = error <= 100.0 * 2.2e-16 * norm(history[0]);
            if (only_round_off && step_limited_by_stability)
                factor_bdf = 2.0;
            else if (only_round_off || factor_bdf < 5.0 * factor_adams)
                return false;
        }
        stiff = !stiff;
        steps_to_method_choice = 20;
        change_step(stiff ? factor_bdf : factor_adams);
        return true;
    }

    /* One step.  If its error is too large, it is repeated with a shorter step; false if ten
     * attempts have failed. */
    bool one_step()
    {
        for (int k = 0; k < n_unknowns; k++)
            weight[k] = 1.0 / (rtol * std::fabs(history[0][k]) + atol);
        for (int attempt = 1; attempt <= 10; attempt++)
        {
            const double r_before = r;
            r += step;
            shift_history(1.0);                                                    // 1. predict
            correct();                                                             // 2. correct
            const double error = norm(correction) / METHODS[stiff].error[order][1];
            if (error > 1.0)                                                       // 3. test
            {
                r = r_before;
                shift_history(-1.0);
                choose_order(error, attempt);
                growth_max = 2.0;
                continue;
            }
            for (int j = 0; j <= order; j++)
                for (int k = 0; k < n_unknowns; k++)
                    history[j][k] += METHODS[stiff].l[order][j] * correction[k];
            if (--steps_to_method_choice < 0 && choose_method(error))              // 4. choose
                return true;
            if (--steps_to_order_choice == 0)
                choose_order(error, 0);
            else if (steps_to_order_choice == 1)
                correction_before = correction;       // for the choice after the next step
            return true;
        }
        return false;
    }

    /* y at the radius r_out: steps until r_out is reached, then the Taylor series there; false if
     * LSODA does not get there */
    bool integrate_to(double r_out, double *y_out)
    {
        while ((r_out - r) / step > 1e-9)
        {
            if (step == 0.0)                          // a number was too large for the computer
                return false;
            if ((r_end - r) / step < 1.0)             // no step goes beyond the last radius
                change_step((r_end - r) / step);
            if (!one_step())
                return false;
        }
        const double s = (r_out - r) / step;          // y(r_out) = sum_j history[j] s^j
        std::copy(history[order].begin(), history[order].end(), y_out);
        for (int j = order - 1; j >= 0; j--)
            for (int k = 0; k < n_unknowns; k++)
                y_out[k] = history[j][k] + s * y_out[k];
        return true;
    }
};

/* One branch of the h-ODE for all partial waves, from y = 0 at the radius r_out[0] to
 * r_out[n_r - 1].  y receives the state at every radius of r_out, one row of 6 n_waves N^2 numbers
 * per radius.  Returns 1, or 0 if LSODA has not reached the last radius.  Array(x, x + k) is a copy
 * of the k numbers that begin at x. */
extern "C" int lsoda_h_ode(int minus_branch, int n_waves, int N, const double *nu,
                           const double *kappa_i, const double *log_kappa_power,
                           int n_spline, const double *spline_r, const double *spline_c,
                           double rtol, double atol, double max_step,
                           int n_r, const double *r_out, double *y)
{
    HOde h_ode = {minus_branch == 1, n_waves, N, Array(nu, nu + n_waves),
                  Array(kappa_i, kappa_i + N),
                  Array(log_kappa_power, log_kappa_power + n_waves * N),
                  Array(spline_r, spline_r + n_spline),
                  Array(spline_c, spline_c + 4 * (n_spline - 1) * N * N),
                  Array(n_waves * N), Array(n_waves * N * N), 0.0};
    const int n_unknowns = 6 * n_waves * N * N;
    Lsoda lsoda = {h_ode, n_unknowns, r_out[0], r_out[n_r - 1], rtol, atol, max_step};
    lsoda.first_step();
    std::fill(y, y + n_unknowns, 0.0);
    for (long k = 1; k < n_r; k++)
        if (!lsoda.integrate_to(r_out[k], &y[k * n_unknowns]))
            return 0;
    return 1;
}
