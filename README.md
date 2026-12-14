# Self-Certifying Policy Iteration: code of the final report

This folder contains the code of the experiments in the final report: the lane-keeping task of Section 4 and
Appendix D, and the three experiments of Appendix E. The code uses NumPy, SciPy and Matplotlib.

## Layout

| Path | Content |
|---|---|
| `scpi/` | Library: systems, policies, certificates (barrier, contraction metric), certified radius, safety filter |
| `experiments/` | One script per experiment, and the script that draws the figures of the report |
| `requirements.txt` | Python packages |

The scripts write tables to `results/` and figures to `figures/`. No results are stored in this folder, so the
experiments have to be run before the figures can be drawn.

## Setup

Run all commands from this folder.

```
pip install -r requirements.txt
mkdir results figures
```

## Experiments

The lane task uses the seeds 0 to 4. A script with `--seed` runs one seed; `--mode agg` then writes the table over
all seeds found in `results/`.

### Lane task (Section 4, Appendix D)

| Report | Script | Runs |
|---|---|---|
| Random search, certified: Table 1 (row 1), Figure 3a, the run without the reserve | `experiments/unicycle_ps2_compare.py` | `scpi` certified, `scpi0` certified without the reserve, `free` fixed step and no certificate, `pen` fixed step with a penalty |
| Step rules without a certificate, random search: Table 2 | `experiments/unicycle_nocert_controls.py` | `fix`, `fixpen`, margin rule with `c = 1, 4, 16` (`clr`, `clr4`, `clr16`) |
| PPO-style learner: Table 1 (row 2), Table 3, Figure 4 | `experiments/unicycle_ppo_family.py` | `cert` certified, `mrg` margin rule, `pen`, `lag`, `fix` |
| Network policy: Table 1 (row 3), Table 3, Figure 4 | `experiments/unicycle_nn_feedforward.py` | `cert`, `mrg`, `fix` |

```
# random search (repeat with --seed 1 --tag s1, ..., --seed 4 --tag s4)
python experiments/unicycle_ps2_compare.py --seed 0 --tag s0
python experiments/unicycle_ps2_compare.py --mode agg

# step rules without a certificate (seeds 0 to 4)
python experiments/unicycle_nocert_controls.py --seed 0
python experiments/unicycle_nocert_controls.py --mode agg

# PPO-style learner (seeds 0 to 4)
python experiments/unicycle_ppo_family.py --seed 0
python experiments/unicycle_ppo_family.py --mode agg

# network policy (seeds 0 to 4)
python experiments/unicycle_nn_feedforward.py --seed 0
python experiments/unicycle_nn_feedforward.py --mode agg
```

Run `unicycle_ps2_compare.py` first: the other three scripts take the first certified radius `r_0` from its stored
summary of the same seed. The table of the network policy also reads the results of the PPO-style learner. The
outputs are `results/v4_lane_*`, `results/v4_lanectl_*`, `results/v11_ppofam_*` and `results/v17_lanenn_*`.

The PPO-style learner itself is in `experiments/unicycle_ppo_certified.py`, which uses
`experiments/unicycle_gradient_swap.py`; both are imported by the two scripts above.

### Appendix E.1: random linear closed loops (Figure 3b, Table 4)

```
python experiments/random_linear_benchmark.py
```

Draws 2000 random closed loops (seed 0) and compares the certified radius with the largest safe radius.
Outputs: `results/v8_randlin.csv`, `results/v8_randlin_summary.json`.

### Appendix E.2: vehicle with gain updates (Figure 3c, Figure 5)

```
python experiments/vehicle_gain_scpi.py
```

Runs the certified gain updates of the planar double integrator, at most 150 rounds, and records the contraction
rate of every new loop and its bound from Theorem 2. Outputs: `results/v1_vehicle_summary.json`,
`results/v1_vehicle_rounds.csv`.

### Appendix E.3: without relearning the certificate (Figure 3d, Table 5, Figure 6)

```
python experiments/plot_lane_stale_slide.py
```

Keeps the certificate of round 0 and evaluates it on the later policies of the learner. It replays the stored runs
`free` of `unicycle_ps2_compare.py` and `fix` of `unicycle_nocert_controls.py`, so these have to be run first.
About 4 minutes. Outputs: `results/v4_lane_stale_*`.

## Figures of the report

```
python experiments/plot_report_exp.py main training vehicle stale
```

| Name | File | Figure |
|---|---|---|
| `main` | `figures/report_exp.pdf` | Figure 3 |
| `training` | `figures/report_lane_training.pdf` | Figure 4 |
| `vehicle` | `figures/report_vehicle.pdf` | Figure 5 |
| `stale` | `figures/report_stale.pdf` | Figure 6 |

The script reads the stored results of all experiments above, prints the numbers that the report quotes with each
figure and checks them against the stored summaries. It imports `experiments/plot_unicycle_controls.py` and
`experiments/plot_vehicle_stale_slide.py`. Call it with the four names above: the other names that it accepts
belong to figures that are not in the report.

Figures 1 and 2 of the report are drawings and are not produced by this code.

## Library

| Module | Content |
|---|---|
| `scpi/unicycle.py` | Lane task: system, tracking policy with feed-forward, time-indexed certificates, radius, filter |
| `scpi/barrier_learning.py` | Barrier from trajectory data by a margin linear program |
| `scpi/vehicle.py` | Planar vehicle: system, policies, constant contraction metric, filter, certificate of one round |
| `scpi/certificates.py` | Contraction metric, barrier and the constants that enter the radius |
| `scpi/systems.py` | Discrete-time control-affine systems and LQR synthesis |
| `scpi/integrator.py` | Planar single integrator; provides the flow metric used by the lane task |
| `scpi/regions.py` | Boxes for initial sets and grids |
| `scpi/report.py` | Console tables |
