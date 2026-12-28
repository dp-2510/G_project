# fast_pipeline_on_shell

This is the pipeline of the folder `on_shell_pipeline/` with one difference: the h-ODE, which takes
most of the computing time, is solved in C++ and not in Python.  A run is much faster, and
lnD_ren_on_shell stays the same within its numerical error.  To study how lnD_ren_on_shell is
computed, take the pipeline of `on_shell_pipeline/`: there every equation stands in the Python
codes.

For N scalar fields with a polynomial potential V of degree <= 4 the pipeline computes

- the vacua of V and the bounce phi_b(r) between two of them, with its action S_E,
- lnD_ren_on_shell, the logarithm of the renormalized fluctuation determinant of this bounce without
  its zero modes (dimensional regularization, on-shell scheme),
- the decay rate per unit volume, gamma = (S_E/(2 pi))^2 exp(-S_E - lnD_ren_on_shell/2),
- and, with separate codes, the Green's function on the bounce, unrenormalized and renormalized.

**The on-shell scheme.**  ln D has two divergent terms, the tadpole (Born order 1 in the interaction
Hessian U_int) and the fish (Born order 2).  The counterterm of each is its own loop at zero
momentum.  The loop of the tadpole does not depend on the external momentum, so its counterterm
cancels it completely.  Of the loop Pi_ij(q^2) of the fish the difference Pi_ij(q^2) - Pi_ij(0) is
left.  With these counterterms the position of the false vacuum and the squared masses m_i^2 (the
curvatures of V there) keep their tree values at one loop.  The third and the fourth derivatives of
V there do not: the loops add to them.  The numbers given with `--couplings` are the parameters of
this scheme.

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

The first run translates the C++ files with the compiler clang++, which takes a few seconds.  If
clang++ is missing: `xcode-select --install` installs it on macOS, the package clang on Linux.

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
Sigma_dang               -1.022984    n = 0, 1:  Delta_0 = 6.049122, Delta_1 = 22.109168
sum I_n(s2_max)         -98.550326    n = 2..48, s2_max = 269.779
sum T_n(s2_max)          -0.334148
Zcal                     -2.624708    a = -13207.1 (A3 = -13227.5)
-A2_on_shell/2           11.730194
lnD_ren_on_shell        -90.801972
S_E                     282.862385
ln gamma               -229.847232    gamma = 10^(-99.8214)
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
|     field_equation_test                    how accurate the CT-bounce and the polished one are
|     dangerous_mode_eigenvalues             the negative mode and the zero mode eigenvalue
|
|   STAGE 1: the partial traces of the Green's function
+-- G_partial_traces                         -> G_partial_traces_<tag>.npz
|     greens_function                        h-ODE, constant Wronskian, Green's function, traces
|       fv_analytic_toolbox                  the Bessel functions of the free modefunctions
|       compiled_engine                      the solve of the h-ODE in C++
|
|   STAGE 2: the renormalized determinant
+-- lnD_ren_on_shell                         -> lnD_ren_on_shell_<tag>.npz
      s2_integral_and_tails                  the s2 integral, the high-s2 and the high-n tail
      addback_fish_on_shell                  the fish addback of the on-shell scheme

pipeline_helpers                             for all codes: the options, the result files
add_on_greensfct/, plot_add_on_greensfct/    the Green's function itself, and its figures
plot_computation/                            the figures of the vacua, the bounce, the determinant
requirements.txt                             the python packages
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

## 4. The codes of the on-shell scheme, and the C++ code

In `plot_computation/` the code `<name>` is the file `<name>_vgeneral_phi_v2.py`, too, in the other
folders named here the file `<name>_v2.py`.

- **lnD_ren_on_shell**: integrates the table of the partial traces over s2, takes the poles of the
  negative mode and of the zero modes out of the partial waves n = 0, 1 and adds them back in
  analytical form (Sigma_dang), adds the tails and the fish addback, and prints every term,
  lnD_ren_on_shell and the decay rate.
- **addback_fish_on_shell**: the finite rest of the fish, -A2_on_shell/2, a momentum integral over
  the squared Fourier transform of U_int times [Pi_ij(q^2) - Pi_ij(0)].
- **compiled_engine**: solves the h-ODE with the C++ files of the folder
  `computation/compiled_engine/`.  `bessel.cpp` computes the Bessel functions, `h_ode.cpp` the
  right-hand side of the h-ODE, and `lsoda.cpp` is the solver LSODA.  The beginning of
  `compiled_engine.h` explains how to read the lines of C++.  The authors of LSODA are Linda R.
  Petzold and Alan C. Hindmarsh (the original in Fortran, a part of ODEPACK), Hon Wah Tam and Heng
  Li (the version in C), Dilawar Singh (the version in C++, package libsoda) and Nicholas Wogan
  (package numbalsoda).  `lsoda.cpp` is adapted from the C++ version in numbalsoda; its licenses are
  in `LICENSE_numbalsoda_LSODA.txt` of the same folder.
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
