#!/bin/bash
# run_diagnostic_plots_vgeneral_phi_v2.sh -- draws all figures of one finished run from its result
# files into pictures/pictures_<potential>_<bounce>/:
#   plot_computation/run_diagnostic_plots_vgeneral_phi_v2.sh [--data-dir DIR] [--tag TAG]
# (default: the newest run in results).  PY names the python interpreter.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1
for figure in bounce_gallery hessian_components hessian_eigenvalues \
              hessian_eigenframe_rotation_two_field det_C G_partial_trace_n0_n1 \
              core_eq_fictitious_vs_s2 lnD_ren_on_shell_parts lnD_ren_on_shell_high_n_fit; do
  ${PY:-python3} "plot_computation/plot_${figure}_vgeneral_phi_v2.py" "$@"
done
