# PEGA-to-AWS migration: resolution-preserving compilation, partition-complete certification and exit-aware placement

Code for the manuscript *Resolution-Preserving Compilation and Partition-Complete Certification for Automated Migration of PEGA Applications to AWS Cloud Infrastructure*.

Every number, table and figure in the paper is produced by the scripts in this folder. All files sit in one flat folder.

## Contents

| File | Purpose |
|---|---|
| `pegasynth.py` | PegaSynth generator of PEGA-style applications (classes with pattern/directed inheritance, ruleset stack, access groups, availability, circumstances, case types, workload) |
| `resolution.py` | Reference rule-resolution interpreter, RPC compiler to Amazon States Language Choice states, ASL interpreter, baseline translators and ablations, context partition |
| `equivalence.py` | Mutation operators M1–M8, exact divergence over the partition, operational / boundary-value / PCDC test strategies, Clopper–Pearson bounds |
| `costmodel.py` | Migration-unit graph, AWS price model (US East list prices, Dec 2026), latency model, plan evaluator |
| `placement.py` | Baselines (rehost, replatform, practitioner mapping, Louvain, spectral, greedy), simulated annealing, factorised straight-through Gumbel-softmax relaxation, RSA |
| `exp_common.py` | Corpus definition (40 applications) |
| `exp_resolution.py` | RQ1: fidelity and case-trace equivalence |
| `exp_certify.py` | RQ2: mutation detection and certified bounds (`main` and `stress`) |
| `exp_placement.py` | RQ3: `main`, `ablation`, `sens`, `scale` |
| `fix_replatform.py` | Re-scores the replatform baseline with timers on EventBridge Scheduler + Lambda |
| `exp_pergroup.py` | Per-access-group fidelity and the worked example of Table IV |
| `values.py`, `values_place.py` | Compute every reported statistic and the placement figures |
| `fig_arch.py`, `fig_results.py`, `fig_pergroup.py`, `fig_cells.py` | Architecture figure and the RQ1/RQ2 figures |
| `run_all.sh` | Runs the whole pipeline |

## Requirements

Python 3.11 or newer (tested with 3.13), NumPy, SciPy, NetworkX, PyTorch (CPU), Matplotlib, Pillow. Install with

```
pip install -r requirements.txt
```

## Running

```
bash run_all.sh
```

Results are written to `results/` and figures to `figures/`. On a 2-vCPU machine the full pipeline takes several hours, mostly in the placement experiments, whose optimisers run for a fixed wall-clock budget per application. Because annealing budgets are measured in seconds, placement numbers can differ slightly between machines; the resolution and certification results are deterministic.

## Notes

- No production PEGA rule base is used or included. The generator follows the documented PEGA rule-resolution order (class, ruleset, circumstance, circumstance date, date range, version; withdrawn masking; access-group ruleset caps).
- Prices are list prices for US East (N. Virginia) read from the AWS pricing pages in December 2026. PEGA licensing is not modelled.
- Latency overheads are modelling assumptions; see Table VI of the paper and the `LAT` dictionary in `costmodel.py`.
