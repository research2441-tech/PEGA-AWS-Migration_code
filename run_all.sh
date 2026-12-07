#!/usr/bin/env bash
# Full pipeline: experiments, statistics and figures.
set -e
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p results figures
python3 exp_resolution.py   > results/resolution.log
python3 exp_certify.py main > results/certify_main.log
python3 exp_certify.py stress > results/certify_stress.log
python3 exp_placement.py main     > results/placement_main.log
python3 fix_replatform.py
python3 exp_placement.py ablation > results/placement_ablation.log
python3 exp_placement.py sens     > results/placement_sens.log
python3 exp_placement.py scale    > results/placement_scale.log
python3 exp_pergroup.py > results/pergroup.log
python3 values.py
python3 values_place.py
python3 fig_arch.py
python3 fig_results.py all
python3 fig_pergroup.py
python3 fig_cells.py
echo "done: see results/ and figures/"
