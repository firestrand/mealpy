# Latent-Space Benchmark Experiments

This folder implements a reproducible benchmark runner for testing whether latent-space optimization can reduce function evaluations (NFE) on high-dimensional black-box functions.

Implemented method family:

- `m0_de_x`: DE in original `x`-space.
- `m0_cma_x`: CMA-ES in original `x`-space.
- `m1_vae_x_cma_z`: unsupervised VAE (`x -> z -> x`) + CMA-ES in latent `z`.
- `m2_vae_xy_cma_z`: VAE + objective predictor head + CMA-ES in `z`.
- `m3_vae_xy_surrogate_de_z`: VAE + objective head + surrogate-assisted latent DE.

## Dependencies

The repository already includes `opfunu`, `numpy`, and `scipy`. You also need:

```bash
pip install torch cma
```

For BBOB/COCO:

```bash
pip install cocoex
```

## First-pass run (recommended)

This mirrors the initial, hard-to-misinterpret pass:

- suite: BBOB noiseless
- dimension: 50
- budget: `N_total = 200D`
- DOE: `N_init = 20D`
- methods: `m0_cma_x`, `m1_vae_x_cma_z`, `m2_vae_xy_cma_z`

```bash
python -m experiments.latent_space_benchmark.run_benchmark \
  --suite bbob \
  --dims 50 \
  --functions 1-24 \
  --seeds 0-14 \
  --methods m0_cma_x,m1_vae_x_cma_z,m2_vae_xy_cma_z \
  --n-total-factor 200 \
  --n-init-factors 20 \
  --latent-dims 16 \
  --bbob-observer-dir history/latent_space_benchmark/coco_logs \
  --output history/latent_space_benchmark/bbob_first_pass
```

## CEC run example

```bash
python -m experiments.latent_space_benchmark.run_benchmark \
  --suite cec2017 \
  --dims 50,100 \
  --functions 1-30 \
  --seeds 0-14 \
  --methods m0_cma_x,m0_de_x,m1_vae_x_cma_z,m2_vae_xy_cma_z,m3_vae_xy_surrogate_de_z \
  --n-total-factor 200 \
  --n-init-factors 20,50 \
  --latent-dims 8,16,32,64 \
  --output history/latent_space_benchmark/cec_grid
```

Default latent dimensions when `--latent-dims` is omitted:

- `D <= 50`: `8,16,32`
- `50 < D <= 100`: `16,32,64`

## Output files

- `summary.csv`: one row per run with final performance and success flag.
- `curves.csv`: per-evaluation best-so-far traces for NFE-convergence analysis.
- Optional COCO logs: if `--bbob-observer-dir` is set, BBOB runs also emit COCO observer files for standard post-processing tools.

## Post-analysis

```bash
python -m experiments.latent_space_benchmark.analyze_results \
  --summary history/latent_space_benchmark/bbob_first_pass/summary.csv \
  --curves history/latent_space_benchmark/bbob_first_pass/curves.csv \
  --output history/latent_space_benchmark/bbob_first_pass/analysis \
  --target-error 1e-8
```

This exports:

- `aggregate_summary.csv`
- `ert_table.csv`
- `rank_summary.csv` (if rankable)
- `wilcoxon_holm.csv` (if enough paired function samples)
