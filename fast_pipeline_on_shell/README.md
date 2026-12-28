# fast_pipeline_on_shell

This is the pipeline of the folder `on_shell_pipeline/` with one difference: it solves the h-ODE
in a faster way.  The h-ODE itself and its boundary conditions are the same:

```text
d^2h_{ia}/dr^2 + P_i dh_{ia}/dr = sum_j K_ij [delta_ja + h_{ja}]
```

The h-basisfunctions h_{ia}(r) have to be found.  P_i and K_ij contain only the bounce and Bessel
functions, so they are known at every radius r.  The h-ODE has to be solved for every partial wave n
at many values of s2, and this takes most of the computing time.

**The original pipeline guesses and corrects.**  Its solver LSODA goes from one radius to the next:

1. At the old radius h_{ia} and dh_{ia}/dr are known.
2. LSODA guesses both at the new radius.
3. It puts the guess into the h-ODE.  This gives d^2h_{ia}/dr^2 at the new radius.
4. From d^2h_{ia}/dr^2 it calculates dh_{ia}/dr and h_{ia} again.  This corrects the guess.
5. It repeats the steps 3 and 4 until the numbers no longer change.

This works only if the new radius is very close to the old one.  So LSODA needs many small steps.

**This pipeline does not guess.  It solves equations:**

1. The radius from 0 to r_max is cut into a few long intervals.
2. At the beginning of an interval h_{ia} and dh_{ia}/dr are known.  In the first interval both are
   0: this is the boundary condition.
3. In the interval 16 radii are chosen.  The unknown numbers are d^2h_{ia}/dr^2 at these 16 radii.
   They stay unknown for now, like x in an equation.
4. The integral of d^2h_{ia}/dr^2 is dh_{ia}/dr, and the integral of dh_{ia}/dr is h_{ia}.  On a
   computer an integral is a sum: every value times a known number, as in Simpson's rule.  In this
   way dh_{ia}/dr and h_{ia} at the 16 radii are written with the unknown numbers of step 3.
5. This is put into the h-ODE at each of the 16 radii.  Now the h-ODE contains only the unknown
   numbers of step 3, and there are as many equations as unknown numbers.
6. numpy solves these equations with one command, `numpy.linalg.solve`.
7. With the solution the sums of step 4 give dh_{ia}/dr and h_{ia}, also at the end of the interval.
8. The end of this interval is the beginning of the next one.

**A small example of the difference.**  Take the equation x = 1 - 2x.

- Guess and correct: the guess x = 1 gives 1 - 2 = -1.  Then x = -1 gives 3, and x = 3 gives -5.
  The numbers run away.  With a small factor they come to rest: x = 1 - 0.1x gives 1, 0.9, 0.91,
  0.909.  In the h-ODE this factor is small only if the step in r is small.
- Solve: 3x = 1, so x = 1/3.  This works with every factor, so the step in r can be long.

**Why this is faster.**  Guessing works only in small steps, solving also works in long ones.  A few
long intervals replace many small steps, and numpy calculates all partial waves n of an interval at
once.  lnD_ren_on_shell stays the same within its numerical error.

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
Sigma_dang               -1.022984    n = 0, 1:  Delta_0 = 6.049940, Delta_1 = 22.112436
sum I_n(s2_max)         -98.550863    n = 2..48, s2_max = 270
sum T_n(s2_max)          -0.333614
Zcal                     -2.624710    a = -13207.1 (A3 = -13227.5)
-A2_on_shell/2           11.730194
lnD_ren_on_shell        -90.801978
S_E                     282.862385
ln gamma               -229.847229    gamma = 10^(-99.8214)
```

It takes less than a minute.  A bounce that does not have exactly one negative mode does not
describe the decay of a false vacuum; the run then stops after stage 0.

**Step 3: the figures**, drawn from the result files into `pictures/`:

```bash
plot_computation/run_diagnostic_plots_vgeneral_phi_v2.sh
```

This command and every code that needs a run take the newest run in `results/`, even if it stopped
early; `--data-dir` names another folder and `--tag` another run.  The name of a run, `<tag>` below,
is `vgeneral_phi_v2_<pair>_<checksum of the potential>`.  The driver prints it at the start, and
everything that a run prints is also in `results/<tag>.log`.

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
codes serve another stage, too: stage 0 takes the constant Wronskian from **greens_function**;
stage 1 takes the test for exactly one negative mode from **dangerous_mode_eigenvalues** and, for
the errors of its cutoffs, the integral and the tails from **s2_integral_and_tails**.  The three
stages compute

```text
lnD_ren_on_shell = Sigma_dang + sum_{n=2}^{n_max} [I_n(s2_max) + T_n(s2_max)] + Zcal - A2_on_shell/2
```

The number 0.01 in the function `error_max` of **s2_integral_and_tails** is the largest error that
each of the two cutoffs, n_max and s2_max, may leave in lnD_ren_on_shell.  Changing it from 0.01 to
0.001 makes lnD_ren_on_shell more accurate: the run then raises the cutoffs further and takes
longer.  With a very thin bubble wall the limit is 3e-6 of the sum over n, and the change has no
effect.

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
