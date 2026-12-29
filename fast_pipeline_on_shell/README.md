# fast_pipeline_on_shell

This is the pipeline of the folder `on_shell_pipeline/` with one difference: it solves the h-ODE
in a faster way.  The h-ODE itself and its boundary conditions are the same:

```text
d^2h_{ia}/dr^2 + P_i dh_{ia}/dr = sum_j K_ij [delta_ja + h_{ja}]
```

The h-basisfunctions h_{ia}(r) have to be found.  P_i and K_ij contain only the bounce and Bessel
functions, so they are known at every radius r.  The h-ODE has to be solved for every partial wave n
at many values of s2, and this takes most of the computing time.

**The original pipeline integrates the h-ODE in many small steps.**  Its solver LSODA goes from one
radius to the next:

1. At the radii that LSODA has already reached, h_{ia} and dh_{ia}/dr are known.
2. From these values it calculates approximate values of both at the next radius.
3. It puts them into the h-ODE.  This gives d^2h_{ia}/dr^2 at the next radius.
4. With d^2h_{ia}/dr^2 it calculates both at the next radius again, now more accurately.
5. It repeats the steps 3 and 4 until the numbers no longer change.

This is accurate only if the next radius is very close.  So LSODA needs many small steps.

**This pipeline integrates the same h-ODE in a few long intervals.**  It calculates h_{ia} at 16
radii at once:

1. The radius from 0 to r_max is cut into a few long intervals.
2. At the beginning of an interval h_{ia} and dh_{ia}/dr are known.  In the first interval both are
   0: this is the boundary condition.
3. In the interval 16 radii r_1, ..., r_16 are chosen.  The unknown numbers are the second
   derivatives at these radii, d^2h_{ia}/dr^2(r_1), ..., d^2h_{ia}/dr^2(r_16).
4. dh_{ia}/dr(r_k) is its value at the beginning r_0 of the interval plus the integral of
   d^2h_{ia}/dr^2 from r_0 to r_k.  The integral is the area under a smooth curve through the 16
   unknown numbers.  This area is a sum: every unknown number is multiplied by a known number S_kl:

   ```text
   dh_{ia}/dr(r_k) = dh_{ia}/dr(r_0)
                     + S_k1 d^2h_{ia}/dr^2(r_1) + S_k2 d^2h_{ia}/dr^2(r_2) + ...
                     + S_k16 d^2h_{ia}/dr^2(r_16)
   ```

   The numbers S_k1, ..., S_k16 depend only on the positions of the 16 radii.  The code calculates
   them once, before it solves the h-ODE.
5. h_{ia}(r_k) is calculated from dh_{ia}/dr in the same way, with the same numbers S_kl:

   ```text
   h_{ia}(r_k) = h_{ia}(r_0) + S_k1 dh_{ia}/dr(r_1) + ... + S_k16 dh_{ia}/dr(r_16)
   ```

6. Both sums are put into the h-ODE at each of the 16 radii.  Now the h-ODE contains only the
   unknown numbers of step 3, and there are as many equations as unknown numbers.
7. numpy solves these equations with one command, `numpy.linalg.solve`.
8. The solution is put into the sums of the steps 4 and 5.  They give dh_{ia}/dr and h_{ia} at the
   16 radii, and in the same way at the end of the interval.
9. The end of this interval is the beginning of the next one.

**Why this is faster.**  The equations give the values at all 16 radii directly, without approximate
values first.  So an interval can be much longer than a step of LSODA.  A few long intervals replace
many small steps, and numpy calculates all partial waves n of an interval at once.
lnD_ren_on_shell stays the same within its numerical error.

For N scalar fields with a polynomial potential V of degree <= 4 the pipeline computes

- the vacua of V and the bounce phi_b(r) between two of them, with its action S_E,
- lnD_ren_on_shell, the logarithm of the renormalized fluctuation determinant of this bounce without
  its zero modes (dimensional regularization, on-shell scheme),
- the decay rate per unit volume, gamma = (S_E/(2 pi))^2 exp(-S_E - lnD_ren_on_shell/2),
- and, with separate codes, the Green's function on the bounce, unrenormalized and renormalized.

**The on-shell scheme.**  ln D has two divergent terms, the tadpole and the fish.  The counterterm
of each is minus its own loop at zero momentum.  The loop of the tadpole does not depend on the
external momentum, so its counterterm cancels it completely.  Of the loop Pi_ij(q^2) of the fish the
difference Pi_ij(q^2) - Pi_ij(0) is left.  With these counterterms the position of the false vacuum
and the squared masses m_i^2 (the curvatures of V there) keep their tree values at one loop.  The
third and the fourth derivatives of V there do not: the loops add to them.  The numbers given with
`--couplings` are the parameters of this scheme.

## 1. Installation

Python 3.11 or newer is needed.

```bash
git clone https://github.com/dp-2510/G_project.git
cd G_project/fast_pipeline_on_shell
python3 -m venv env
echo 'export PYTHONDONTWRITEBYTECODE=1' >> env/bin/activate     # no __pycache__ folders
source env/bin/activate
python -m pip install -r requirements.txt
```

All commands below are started in the folder of the pipeline, with the environment active.

## 2. A run in three steps

**Step 1: the potential and its vacua.**  The example is

```text
V = 1.2 - 2 x^2 - 2 y^2 + x y^2 + 0.15 x^2 y^2 + x^4 + y^4
```

```bash
./run_vgeneral_phi_v2_on_shell_production.sh --fields x,y \
    --couplings 'c=1.2,x2=-2,y2=-2,xy2=1,x2y2=0.15,x4=1,y4=1'
```

Every monomial has a name: `xy2` is x y^2, `c` is the constant term, which changes neither the vacua
nor the bounces.  The command lists the vacua and draws them in
`results/plot_vacua_vgeneral_phi_v2.png`.  They are ordered by their height in the inverted
potential -V, vacua of equal height by their position: TV, the true vacuum, is the first, FV, the
false vacuum, the last, and M0, M1, ... are those between them.

**Step 2: a bounce and its determinant.**  The same command with `--pair <false>_<true>`, two vacua
of different height, the true vacuum higher in -V:

```bash
./run_vgeneral_phi_v2_on_shell_production.sh --fields x,y \
    --couplings 'c=1.2,x2=-2,y2=-2,xy2=1,x2y2=0.15,x4=1,y4=1' --pair M1_TV
```

The run ends with the terms of lnD_ren_on_shell and the decay rate:

```text
Sigma_dang               -1.022901    n = 0, 1:  Delta_0 = 6.916776, Delta_1 = 25.577165
sum I_n(s2_max)         -99.193398    n = 2..52, s2_max = 642
sum T_n(s2_max)          -0.061975
Zcal                     -2.256919    a = -13218.9 (A3 = -13227.5)
-A2_on_shell/2           11.730194
lnD_ren_on_shell        -90.804999
S_E                     282.862385
ln gamma               -229.845719    gamma = 10^(-99.8207)
```

It takes less than a minute.  A bounce that does not have exactly one negative mode does not
describe the decay of a false vacuum; the run then stops after stage 0.  If the masses of the fields
are too different for a bubble of this size, lnD_ren_on_shell would not be reliable: the run then
stops already in stage 0, and the bounce is not stored.  The message says why, and what to change in
the potential.

**Step 3: the figures**, drawn from the result files into `pictures/`:

```bash
plot_computation/run_diagnostic_plots_vgeneral_phi_v2.sh
```

This command and every code that needs a run take the newest run in `results/` that has finished
stage 0, even if it stopped later; `--data-dir` names another folder and `--tag` another run.  The
name of a run, `<tag>` below, is `vgeneral_phi_v2_<pair>_<checksum of the potential>`.  The driver
prints it at the start, and everything that a run prints is also in `results/<tag>.log`.

## 3. The structure

```text
run_vgeneral_phi_v2_on_shell_production.sh   the driver: starts the three stages
|
|   STAGE 0: the bounce
+-- bounce                                   -> bounce_data_<tag>.npz
|     potential                              V, its derivatives, its vacua, the primed frame
|     bounce_polish                          the polished bounce and its action S_E
|     dangerous_mode_eigenvalues             the negative mode and the zero mode eigenvalue
|
|   STAGE 1: the partial traces of the Green's function
+-- G_partial_traces                         -> G_partial_traces_<tag>.npz
|     greens_function                        h-ODE, constant Wronskian, Green's function, traces
|       fv_analytic_toolbox                  the Bessel functions of the free modefunctions
|
|   STAGE 2: the renormalized determinant
+-- lnD_ren_on_shell                         -> lnD_ren_on_shell_<tag>.npz
      s2_integral_and_tails                  the s2 integral, the high-s2 and the high-n tail
      addback_fish_on_shell                  the fish addback of the on-shell scheme

pipeline_helpers                             for all codes: the options, the result files
add_on_greensfct/, plot_add_on_greensfct/    the Green's function itself, and its figures
plot_computation/                            the figures of the vacua, the bounce, the determinant
requirements.txt                             the python packages
bounce_test/                                 the test of the bounce
```

The code `<name>` of the three stages is the file `computation/<name>_vgeneral_phi_v2.py`.  Three
codes serve another stage, too: stage 0 takes the constant Wronskian and, for its guard
JUMP-CONDITION, the jump condition of the Green's function from **greens_function**; stage 1 takes
the test for exactly one negative mode from **dangerous_mode_eigenvalues** and, for the errors of
its cutoffs, the integral and the tails from **s2_integral_and_tails**.  The three stages compute

```text
lnD_ren_on_shell = Sigma_dang + sum_{n=2}^{n_max} [I_n(s2_max) + T_n(s2_max)] + Zcal - A2_on_shell/2
```

The number 0.01 in the function `error_max` of **s2_integral_and_tails** is the largest error that
each of the two cutoffs, n_max and s2_max, may leave in lnD_ren_on_shell.  Changing it from 0.01 to
0.001 makes lnD_ren_on_shell more accurate: the run then takes higher cutoffs and more time.  Where
3e-6 of the sum over n is larger, for example with a very thin bubble wall, this is the limit for
n_max, and the change has no effect on n_max.

## 4. The codes of the on-shell scheme, and the solver of the h-ODE

Two words name the order k in the interaction Hessian U_int.  **Dyson order** k is the k-th term of
the Dyson series of the Green's function, (-1)^k (G^v U_int)^k G^v, a matrix in the field
components, with the free Green's function G^v; its partial traces keep the name.  **Born order** k
is the k-th term of the Mercator series of ln D, (-1)^(k+1)/k Tr[(U_int G^v)^k], a number; k = 1 is
the tadpole, k = 2 the fish.

In `plot_computation/` the code `<name>` is the file `<name>_vgeneral_phi_v2.py`, too, in the other
folders named here the file `<name>_v2.py`.

- **lnD_ren_on_shell**: integrates the table of the partial traces over s2, takes the poles of the
  negative mode and of the zero modes out of the partial waves n = 0, 1 and adds them back in
  analytical form (Sigma_dang), adds the tails and the fish addback, and prints every term,
  lnD_ren_on_shell and the decay rate.
- **addback_fish_on_shell**: the finite rest of the fish, -A2_on_shell/2, a momentum integral over
  the squared Fourier transform of U_int times [Pi_ij(q^2) - Pi_ij(0)].
- **greens_function**: at one s2 it solves the h-ODE of all partial waves n together, from r = 0
  outwards and from r_max inwards.  The accuracy of the solver depends on the number
  INTERVAL_LENGTH = 2.0, the length of the radial intervals.  To check it, run once with 1.0:
  lnD_ren_on_shell must stay the same.
- `add_on_greensfct/`: **greensfct_coincident_renorm_on_shell** computes the coincident Green's
  function G(x, x, s2) of the bounce, renormalized in the on-shell scheme: the Dyson orders >= 2 of
  greensfct_coincident_unrenorm, which has to run first, plus the finite rest of the first Dyson
  term.  `plot_add_on_greensfct/`: **plot_greensfct_coincident_renorm_on_shell** draws it.

```bash
python add_on_greensfct/greensfct_coincident_unrenorm_v2.py --s2 1.0
python add_on_greensfct/greensfct_coincident_renorm_on_shell_v2.py --s2 1.0
python plot_add_on_greensfct/plot_greensfct_coincident_renorm_on_shell_v2.py --s2 1.0
```

- `plot_computation/`: **plot_lnD_ren_on_shell_parts** draws lnD_ren_on_shell against the two
  cutoffs, **plot_lnD_ren_on_shell_high_n_fit** the fit behind its high-n tail.

Every other code explains itself in its first lines; `--help` lists the options of a program.
