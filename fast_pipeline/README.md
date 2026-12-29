# fast_pipeline

This is the MSbar pipeline of the main folder with one difference: it solves the h-ODE in a
faster way.  The h-ODE itself and its boundary conditions are the same:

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
many small steps, and numpy calculates all partial waves n of an interval at once.  lnD_ren stays
the same within its numerical error.

For N scalar fields with a polynomial potential V of degree <= 4 the pipeline computes

- the vacua of V and the bounce phi_b(r) between two of them, with its action S_E,
- lnD_ren, the logarithm of the renormalized fluctuation determinant of this bounce without its zero
  modes (dimensional regularization, MSbar scheme, renormalization scale mu = sum_i m_i, with the
  masses m_i of the false vacuum),
- the decay rate per unit volume, gamma = (S_E/(2 pi))^2 exp(-S_E - lnD_ren/2),
- and, with separate codes, the Green's function on the bounce, unrenormalized and renormalized.

lnD_ren is computed with the Green's function method: the trace of the Green's function of every
partial wave n is integrated over the radius and the spectral parameter s2.

## 1. Installation

Python 3.11 or newer is needed.

```bash
git clone https://github.com/dp-2510/G_project.git
cd G_project/fast_pipeline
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

The fields are single lowercase letters except `c`, and every monomial has a name: `xy2` is x y^2,
`c` is the constant term.  Monomials that are not given have the coupling 0.

```bash
./run_vgeneral_phi_v2_production.sh --fields x,y \
    --couplings 'c=1.2,x2=-2,y2=-2,xy2=1,x2y2=0.15,x4=1,y4=1'
```

The vacua are listed, stored in `results/vacua_vgeneral_phi_v2.npz` and drawn in
`results/plot_vacua_vgeneral_phi_v2.png`:

```text
The vacua and their heights -V, without the constant term c of V:
vacuum    height -V    position (x, y)
TV         3.085444    (-1.104972, -1.208683)
M0         3.085444    (-1.104972, 1.208683)
M1         1.203647    (0.912077, -0.693953)
FV         1.203647    (0.912077, 0.693953)
```

The vacua are ordered by their height in the inverted potential -V, vacua of equal height by their
position: TV, the true vacuum, is the first, FV, the false vacuum, the last, and M0, M1, ... are
those between them.  The constant term changes neither the vacua nor the bounces.

**Step 2: a bounce and its determinant.**  The same command with `--pair <false>_<true>`, two vacua
of different height, the true vacuum higher in -V:

```bash
./run_vgeneral_phi_v2_production.sh --fields x,y \
    --couplings 'c=1.2,x2=-2,y2=-2,xy2=1,x2y2=0.15,x4=1,y4=1' --pair M1_TV
```

The run ends with the terms of lnD_ren and the decay rate:

```text
Sigma_dang               -1.022901    n = 0, 1:  Delta_0 = 6.916776, Delta_1 = 25.577165
sum I_n(s2_max)         -99.193398    n = 2..52, s2_max = 642
sum T_n(s2_max)          -0.061975
Zcal                     -2.256919    a = -13218.9 (A3 = -13227.5)
A1_fin                  426.116239
-A2_fin/2              -297.248811
lnD_ren                  26.332235    at mu = 4.36242
S_E                     282.862385
ln gamma               -288.414336    gamma = 10^(-125.2568)
```

It takes less than a minute.  A bounce that does not have exactly one negative mode does not
describe the decay of a false vacuum; the run then stops after stage 0.  If the masses of the fields
are too different for a bubble of this size, lnD_ren would not be reliable: the run then stops
already in stage 0, and the bounce is not stored.  The same happens if a mass m_i of the false
vacuum is 1000 or larger, or smaller than 0.001, because the tadpole addback A1_fin then loses
digits; another mass unit of the couplings helps.  The message says why, and what to change in the
potential.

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
run_vgeneral_phi_v2_production.sh            the driver: starts the three stages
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
+-- lnD_ren                                  -> lnD_ren_<tag>.npz
      s2_integral_and_tails                  the s2 integral, the high-s2 and the high-n tail
      addback_tadpole                        the tadpole addback
      addback_fish                           the fish addback

pipeline_helpers                             for all codes: the options, the result files, mu
add_on_greensfct/, plot_add_on_greensfct/    the Green's function itself, and its figures
plot_computation/                            the figures of the vacua, the bounce, the determinant
requirements.txt                             the python packages
bounce_test/                                 the test of the bounce
```

The code `<name>` of the three stages is the file `computation/<name>_vgeneral_phi_v2.py`.  Four
codes serve another stage, too: stage 0 takes the constant Wronskian and, for its guard
JUMP-CONDITION, the jump condition of the Green's function from **greens_function**; stage 1 takes
the test for exactly one negative mode from **dangerous_mode_eigenvalues** and, for the errors of
its cutoffs, the integral and the tails from **s2_integral_and_tails**; in stage 2 addback_tadpole
takes the Hessian from **potential**.  The three stages compute

```text
lnD_ren = Sigma_dang + sum_{n=2}^{n_max} [I_n(s2_max) + T_n(s2_max)] + Zcal + A1_fin - A2_fin/2
```

## 4. What each code does

Two words name the order k in the interaction Hessian U_int.  **Dyson order** k is the k-th term of
the Dyson series of the Green's function, (-1)^k (G^v U_int)^k G^v, a matrix in the field
components, with the free Green's function G^v; its partial traces keep the name.  **Born order** k
is the k-th term of the Mercator series of ln D, (-1)^(k+1)/k Tr[(U_int G^v)^k], a number; k = 1 is
the tadpole, k = 2 the fish.

### Stage 0: the bounce

- **bounce**: finds and lists the vacua; with `--pair` it computes the bounce between two of them,
  its interaction Hessian U_int(r) and its dangerous mode eigenvalues.  Its guard MASSES stops the
  run if a mass m_i is 1000 or larger, or smaller than 0.001, its guard JUMP-CONDITION if the masses
  are too different for a bubble of this size.
- **potential**: the polynomial V with its derivatives, the search for its vacua, and the potential
  in the primed field space frame, in which the false vacuum lies at the origin and has a diagonal
  Hessian with the squared masses m_i^2.
- **bounce_polish**: solves the radial equation of motion for the polished bounce, starting from the
  CT-bounce of the package CosmoTransitions, and computes the action S_E.
- **dangerous_mode_eigenvalues**: finds the negative mode eigenvalue omega2_00 (n = 0) and the zero
  mode eigenvalue omega2_10 (n = 1), where the constant Wronskian has det C(n, s2 = -omega2) = 0, in
  three steps: coarse s2 grid, refined s2 grid, root finder.

### Stage 1: the partial traces of the Green's function

- **G_partial_traces**: fills a table, the partial trace Gbar^(k>=3)_n(s2) for all partial waves
  n = 0..n_max and all nodes of the s2 grid (and, for three figures, a second one with
  Gbar_n(s2) - Gbar^v_n(s2)).  It takes the cutoff s2_max from a formula that needs only the bounce,
  and raises the cutoff n_max until its error in lnD_ren is below 0.01 (or below 3e-6 of the sum
  over n where this is larger, for example with a very thin bubble wall).
- **greens_function**: at one s2 it solves the h-ODE of all partial waves n together, from r = 0
  outwards and from r_max inwards; for every n it forms the constant Wronskian C and the coincident
  Green's function, and takes the trace over fields and radius of its part of Dyson order >= 3 in
  U_int.  For the guard it computes the error of the jump condition: at r = r' the slope of
  [G_n(r, r', s2)]_ii jumps by -1/r'^3.  The accuracy of the solver depends on the number
  INTERVAL_LENGTH = 2.0, the length of the radial intervals.  To check it, run once with 1.0:
  lnD_ren must stay the same.
- **fv_analytic_toolbox**: the modified Bessel functions I_nu and K_nu of the free modefunctions,
  also where they leave the range of the computer's numbers.

### Stage 2: the renormalized determinant

- **lnD_ren**: integrates the table over s2, takes the poles of the negative mode and of the zero
  modes out of the partial waves n = 0, 1 and adds them back in analytical form (Sigma_dang), adds
  the tails and the addbacks, and prints every term, lnD_ren and the decay rate.
- **s2_integral_and_tails**: the s2 integral I_n up to s2_max, the high-s2 tail T_n above it and the
  high-n tail Zcal above n_max.  The number 0.01 in its function `error_max` is the largest error
  that each of the two cutoffs, n_max and s2_max, may leave in lnD_ren.  Changing it from 0.01 to
  0.001 makes lnD_ren more accurate: the run then takes higher cutoffs and more time.  Where 3e-6
  of the sum over n is larger, this is the limit for n_max, and the change has no effect on n_max.
- **addback_tadpole**, **addback_fish**: A1_fin and -A2_fin/2, the terms of ln D of Born order 1
  and 2, renormalized in the MSbar scheme.  Only these two diverge; the table contains the Dyson
  orders k >= 3.

### For all stages

- **pipeline_helpers**: the options `--data-dir` and `--tag`, reading and writing the result files,
  and the renormalization scale mu = sum_i m_i.

### The Green's function itself: `add_on_greensfct/`

lnD_ren needs only traces of the Green's function.  These codes compute the Green's function itself
on the bounce, a matrix in the N field components, at one spectral parameter s2.  Each code is
started on its own after a run and writes one file into `results/`; the codes of
`plot_add_on_greensfct/` draw the figures listed below.  For example:

```bash
python add_on_greensfct/greensfct_off_coincident_radial_v2.py --n 2 --s2 1.0
python plot_add_on_greensfct/plot_greensfct_off_coincident_radial_v2.py --n 2 --s2 1.0
```

The code `<name>` is the file `add_on_greensfct/<name>_v2.py`; `--help` lists its options.

- **greensfct_off_coincident_radial**: G_n(r, r', s2) of one partial wave n, built from the
  h-basisfunctions and the constant Wronskian.
- **greensfct_off_coincident**: G(x, x', s2), the sum over the partial waves, at one angle between x
  and x'.
- **greensfct_coincident_unrenorm**: G(x, x, s2), which diverges with the cutoff n_max, and the part
  of it that converges, the Dyson orders >= 2.
- **greensfct_coincident_renorm**: the renormalized G(x, x, s2) in the MSbar scheme.  It needs the
  file of greensfct_coincident_unrenorm.
- **greensfct_toolbox**: what these codes share.

The figures: **plot_greensfct_off_coincident_radial**, **plot_greensfct_coincident_unrenorm** and
**plot_greensfct_coincident_renorm** draw the results of the codes of the same names,
**plot_h_functions** the h-basisfunctions of one partial wave, **plot_fv_free_modes** the free
modefunctions.  **plot_toolbox**: what they share.

### The figures: `plot_computation/`

`run_diagnostic_plots_vgeneral_phi_v2.sh` draws all of them for one run, except plot_vacua.  The
code `<name>` is the file `plot_computation/<name>_vgeneral_phi_v2.py`.  **plot_common**: what all
figure codes share.

- **plot_vacua**: the vacua in the inverted potential -V, for up to three fields (drawn in step 1).
- **plot_bounce_gallery**: the bounce profiles and, for two or three fields, the bounce path in the
  potential (drawn in step 2, too, after stage 0).
- **plot_hessian_components**, **plot_hessian_eigenvalues**,
  **plot_hessian_eigenframe_rotation_two_field**: the Hessian along the bounce, its eigenvalues and,
  for two fields, the rotation of its eigenvectors.
- **plot_det_C**: |det C(n, s2)| with the zero crossings of the negative mode and of the zero mode.
- **plot_G_partial_trace_n0_n1**: the partial traces of n = 0 and n = 1 with and without the
  contributions of the dangerous modes.
- **plot_core_eq_fictitious_vs_s2**: the unrenormalized determinant against the cutoff of the s2
  integral; it diverges when this cutoff and n_max grow.
- **plot_lnD_ren_parts**: the numerical part, the analytical part and the sum of both of lnD_ren,
  each against the two cutoffs (six figures).
- **plot_lnD_ren_high_n_fit**: the fit behind the high-n tail.

### The test of the bounce

- `bounce_test/`: **field_equation_test** inserts the CT-bounce, found with the default settings of
  CosmoTransitions, and the polished bounce into the bounce equation of motion, radius by radius and
  for every field component, and computes how strongly each of them violates it, in percent of the
  largest term of the equation at the same radius.  Every run starts it after stage 0.
  **plot_field_equation_test** draws the violation against r.

```bash
python bounce_test/field_equation_test_vgeneral_phi_v2.py
python bounce_test/plot_field_equation_test_vgeneral_phi_v2.py
```
