#!/bin/bash
# run_vgeneral_phi_v2_on_shell_production.sh -- the driver: from a potential to the decay rate of a
# bounce, with lnD_ren_on_shell, the logarithm of its fluctuation determinant, renormalized in the
# on-shell scheme.
#
# STEP 1, without --pair: the vacua of the potential are listed and drawn.
#   ./run_vgeneral_phi_v2_on_shell_production.sh --fields x,y \
#       --couplings 'c=1.2,x2=-2,y2=-2,xy2=1,x2y2=0.15,x4=1,y4=1'
# STEP 2, with --pair <false>_<true>: the bounce between two of these vacua and its decay rate.
#   ./run_vgeneral_phi_v2_on_shell_production.sh --fields x,y \
#       --couplings 'c=1.2,x2=-2,y2=-2,xy2=1,x2y2=0.15,x4=1,y4=1' --pair M1_TV
# Three programs of computation/ run one after the other, each of them writes one result file:
#   stage 0   bounce             the bounce and its dangerous mode eigenvalues
#   stage 1   G_partial_traces   the partial traces of the Green's function
#   stage 2   lnD_ren_on_shell   lnD_ren_on_shell and the decay rate
# After stage 0 the field equation test shows how accurate the bounce is (bounce_test), and the
# pictures of the bounce are drawn (plot_computation/plot_bounce_gallery).
#
# OPTIONS (values without spaces)
#   --fields x,y,...          the scalar fields, single lowercase letters except c
#   --couplings name=value,.. the couplings of the monomials of degree <= 4
#                             (x2 = x^2, xy2 = x y^2, c = the constant term)
#   --pair FALSE_TRUE         the bounce, named by its two vacua
#   --data-dir DIR            the folder of the result files and the log file (default: results)
# In front of the command, for example JOBS=4: PY, the python interpreter (default: python3), and
# JOBS, the number of processes of stage 1 (default: 2).

set -euo pipefail                      # stop at the first command that fails

# ---- the options, two words at a time: the name $1 and the value $2
FIELDS='' COUPLINGS='' PAIR='' DATA_DIR=results
while [ $# -gt 0 ]; do
  case $1 in
    --fields)    FIELDS=$2 ;;
    --couplings) COUPLINGS=$2 ;;
    --pair)      PAIR=$2 ;;
    --data-dir)  DATA_DIR=$2 ;;
    *)           sed '/^$/q' "$0"; exit 1 ;;           # any other option: the text above
  esac
  shift 2
done
cd "$(dirname "$0")"                   # into the folder of this file
mkdir -p "$DATA_DIR"
PY=${PY:-python3}
POTENTIAL=(--fields "$FIELDS" --couplings "$COUPLINGS")

# technical settings of python
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1

# ---- step 1: the vacua
if [ -z "$PAIR" ]; then
  $PY computation/bounce_vgeneral_phi_v2.py "${POTENTIAL[@]}" --data-dir "$DATA_DIR"
  $PY plot_computation/plot_vacua_vgeneral_phi_v2.py --data-dir "$DATA_DIR"
  echo 'Start again with --pair <false>_<true>, two vacua of different height, for example FV_TV.'
  exit
fi

# ---- step 2: the bounce.  The name of the run (its tag) is the pair and a checksum of the
#      potential, so that every bounce of every potential has its own files
TAG=vgeneral_phi_v2_${PAIR}_$(echo "$FIELDS $COUPLINGS" | cksum | cut -d ' ' -f 1)
RUN=(--data-dir "$DATA_DIR" --tag "$TAG")
{                                      # everything up to } is printed and written to the log file
  echo "===== $(date)   run $TAG"
  echo '===== stage 0: the bounce'
  $PY computation/bounce_vgeneral_phi_v2.py "${POTENTIAL[@]}" --pair "$PAIR" "${RUN[@]}"
  $PY bounce_test/field_equation_test_vgeneral_phi_v2.py "${RUN[@]}" || true          # only a test
  $PY plot_computation/plot_bounce_gallery_vgeneral_phi_v2.py "${RUN[@]}"
  echo "===== stage 1: the partial traces of the Green's function"
  $PY computation/G_partial_traces_vgeneral_phi_v2.py "${RUN[@]}" --jobs "${JOBS:-2}"
  echo '===== stage 2: lnD_ren_on_shell'
  $PY computation/lnD_ren_on_shell_vgeneral_phi_v2.py "${RUN[@]}"
} 2>&1 | tee -a "$DATA_DIR/$TAG.log"
