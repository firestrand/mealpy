"""
Run PSO/DE variants against the hard benchmark suite with CMA-ES as baseline.

All algorithms are given the same budget of function evaluations (NFE), each
using its own default population size. CMA-ES (pycma) serves as the gold
standard that PSO/DE are expected to underperform on these functions.

Each benchmark run executes in a separate subprocess via _benchmark_worker.py,
ensuring full OS memory reclamation after each run. This prevents the pymalloc
heap accumulation that occurs with long-lived joblib/loky workers.

Supports incremental mode: existing results are loaded from raw_results.csv
and only missing (algorithm, function, trial) combinations are executed.

Usage:
    # Quick sanity check (low budget)
    python examples/benchmarks/run_pso_de_benchmark.py --quick

    # Full benchmark (default: 100k NFE, 3 trials)
    python examples/benchmarks/run_pso_de_benchmark.py

    # Custom settings
    python examples/benchmarks/run_pso_de_benchmark.py --max-fe 500000 --trials 5 --jobs 8

    # Force full re-run (ignore existing results)
    python examples/benchmarks/run_pso_de_benchmark.py --no-incremental
"""

import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
from pandas import DataFrame, read_csv

# Ensure project root is on the path for local imports
_project_root = str(Path(__file__).resolve().parent.parent.parent)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pso_de_hard_functions import BENCHMARK_FUNCTIONS, NDIM

# Will be overridden if --suite hardmode is used
_SUITE_NAME = "standard"

_WORKER_SCRIPT = str(Path(__file__).resolve().parent / "_benchmark_worker.py")

# CMA Fraction values to sweep for CMAPreconditionedPSO
CMA_FRACTIONS = [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5]

# Base algorithm definitions: (family, name)
BASE_ALGORITHM_DEFS = [
    # PSO baselines
    ("PSO", "OriginalPSO"),
    ("PSO", "CL_PSO"),
    ("PSO", "C_PSO"),
    ("PSO", "HPSO_TVAC"),
    # DE baselines
    ("DE", "OriginalDE"),
    ("DE", "JADE"),
    ("DE", "SADE"),
    # SHADE baselines
    ("SHADE", "OriginalSHADE"),
    ("SHADE", "L_SHADE"),
    ("SHADE", "LSHADEcnEpSin"),
    # Rotation-Invariant PSO variants
    ("RI-PSO", "SymmetricBoundaryPSO"),
    ("RI-PSO", "AntitheticDirectionPSO"),
    ("RI-PSO", "SparseRotationPSO"),
    ("RI-PSO", "InvariantCoefficientPSO"),
    ("RI-PSO", "AngleBasedNeighborhoodPSO"),
    ("RI-PSO", "RotationSensitivityPSO"),
    ("RI-PSO", "SuccessAdaptiveFramePSO"),
    ("RI-PSO", "RadialTangentialPSO"),
    ("RI-PSO", "LowRankOperatorPSO"),
    ("RI-PSO", "AdaptiveSubspacePSO"),
    ("RI-PSO", "WhitenedPSO"),
    ("RI-PSO", "MultiFrameIslandPSO"),
    # State-of-the-art ES/NES baselines (external libraries)
    ("ES", "BIPOP-CMA-ES"),
    ("pypop7", "DDCMA"),
    ("pypop7", "XNES"),
    ("pypop7", "SNES"),
]

# Dynamically build ALL_ALGORITHMS including CMAPreconditionedPSO variants
ALL_ALGORITHMS = []
for family, name in BASE_ALGORITHM_DEFS:
    ALL_ALGORITHMS.append({"family": family, "name": name, "cma_ratio": None})

# Add CMAPreconditionedPSO for each cma_fraction, handling 0% as OriginalPSO
for c_frac in CMA_FRACTIONS:
    algo_display_name = f"CMA+PSO ({int(c_frac * 100)}%)"
    if c_frac == 0.0:
        ALL_ALGORITHMS.append({
            "family": "PSO",
            "name": "OriginalPSO", # Run OriginalPSO for 0% CMA
            "cma_ratio": None,
            "display_name": algo_display_name # Keep display name consistent
        })
    else:
        ALL_ALGORITHMS.append({
            "family": "Hybrid",
            "name": "CMAPreconditionedPSO",
            "cma_ratio": c_frac,
            "display_name": algo_display_name
        })

# Add ddCMA+PSO (pypop7 DDCMA metric learning + HPSO-TVAC in whitened space)
# DDCMA needs more Phase 1 budget than internal CMA: 10-30% vs 5%
DDCMA_PSO_FRACTIONS = [0.1, 0.2, 0.3, 0.4, 0.5]
for c_frac in DDCMA_PSO_FRACTIONS:
    algo_display_name = f"ddCMA+PSO ({int(c_frac * 100)}%)"
    ALL_ALGORITHMS.append({
        "family": "Hybrid",
        "name": "ddCMA+PSO",
        "cma_ratio": c_frac,
        "display_name": algo_display_name
    })

# Add xNES+PSO (Project 5): xNES natural-gradient metric learning + HPSO-TVAC in whitened space
# Tests whether xNES's exponential natural-gradient updates produce useful whitening transforms
XNES_PSO_FRACTIONS = [0.05, 0.1, 0.2, 0.3, 0.5]
for c_frac in XNES_PSO_FRACTIONS:
    algo_display_name = f"xNES+PSO ({int(c_frac * 100)}%)"
    ALL_ALGORITHMS.append({
        "family": "Hybrid",
        "name": "xNES+PSO",
        "cma_ratio": c_frac,
        "display_name": algo_display_name
    })

# Add AdaptiveCMAPSO (Project 1): adaptive metric convergence switching
# Uses log(condition) slope to detect when CMA metric has converged, then switches to PSO
# max_cma_ratio sets the upper bound on CMA budget; the algorithm decides when to switch
ADAPTIVE_CMA_MAX_RATIOS = [0.3, 0.5, 0.8]
for max_ratio in ADAPTIVE_CMA_MAX_RATIOS:
    algo_display_name = f"AdaptiveCMA+PSO (≤{int(max_ratio * 100)}%)"
    ALL_ALGORITHMS.append({
        "family": "Hybrid",
        "name": "AdaptiveCMAPSO",
        "cma_ratio": max_ratio,
        "display_name": algo_display_name
    })

# Add PulseCMAPSO (Project 2): periodic CMA pulses during PSO phase
# When PSO stagnates, a short CMA pulse refreshes the whitening transform
PULSE_CMA_CONFIGS = [
    ("PulseCMAPSO_sw20_pl5", "PulseCMA+PSO (sw=20,pl=5)"),
    ("PulseCMAPSO_sw10_pl5", "PulseCMA+PSO (sw=10,pl=5)"),
    ("PulseCMAPSO_sw20_pl10", "PulseCMA+PSO (sw=20,pl=10)"),
]
for algo_name, display_name in PULSE_CMA_CONFIGS:
    ALL_ALGORITHMS.append({
        "family": "Hybrid",
        "name": algo_name,
        "cma_ratio": 0.15,
        "display_name": display_name,
    })

# Add EnsembleCMA+PSO (Project 6): K independent CMA seeds → multi-swarm PSO
# Each CMA run gets 5% budget (proven sufficient for full convergence), total = K * 5%
ENSEMBLE_CMA_CONFIGS = [
    (2, 0.10, "EnsembleCMA-2x"),
    (3, 0.15, "EnsembleCMA-3x"),
    (4, 0.20, "EnsembleCMA-4x"),
]
for n_ens, c_frac, display_name in ENSEMBLE_CMA_CONFIGS:
    ALL_ALGORITHMS.append({
        "family": "Hybrid",
        "name": "EnsembleCMA+PSO",
        "cma_ratio": c_frac,
        "n_ensembles": n_ens,
        "display_name": display_name,
    })

# Add LMCMAPreconditionedPSO (Project 3): limited-memory CMA metric learning + PSO
# Tests whether PSO needs the full eigenstructure or just a low-rank approximation
LMCMA_PSO_CONFIGS = [
    ("LMCMA_PSO_m5", "LMCMA+PSO (m=5)"),
    ("LMCMA_PSO_m15", "LMCMA+PSO (m=15)"),
    ("LMCMA_PSO_m50", "LMCMA+PSO (m=50)"),
]
for algo_name, display_name in LMCMA_PSO_CONFIGS:
    ALL_ALGORITHMS.append({
        "family": "Hybrid",
        "name": algo_name,
        "cma_ratio": 0.15,
        "display_name": display_name,
    })

# Add SpectralCMAPSO (Project 8): eigenvector-aligned whitening + eigenvalue-scaled v_max
# Tests whether aligning PSO dimensions with CMA eigenaxes improves performance
SPECTRAL_CMA_CONFIGS = [
    ("SpectralCMAPSO_a0.0", "SpectralCMA+PSO (a=0.0)"),
    ("SpectralCMAPSO_a0.25", "SpectralCMA+PSO (a=0.25)"),
    ("SpectralCMAPSO_a0.5", "SpectralCMA+PSO (a=0.5)"),
    ("SpectralCMAPSO_a1.0", "SpectralCMA+PSO (a=1.0)"),
]
for algo_name, display_name in SPECTRAL_CMA_CONFIGS:
    ALL_ALGORITHMS.append({
        "family": "Hybrid",
        "name": algo_name,
        "cma_ratio": 0.05,
        "display_name": display_name,
    })

# Add FullSpace+PSO and DualSpace+PSO (Project 7): A/B test of space representation
# FullSpace: positions+velocities in y-space (y/x inconsistency after boundary clipping)
# DualSpace: positions in x-space, velocities computed via y-space (consistent after clipping)
DUALSPACE_CMA_FRACTIONS = [0.05, 0.15, 0.50]
for c_frac in DUALSPACE_CMA_FRACTIONS:
    pct = int(c_frac * 100)
    ALL_ALGORITHMS.append({
        "family": "Hybrid",
        "name": "FullSpace+PSO",
        "cma_ratio": c_frac,
        "display_name": f"FullSpace+PSO ({pct}%)",
    })
    ALL_ALGORITHMS.append({
        "family": "Hybrid",
        "name": "DualSpace+PSO",
        "cma_ratio": c_frac,
        "display_name": f"DualSpace+PSO ({pct}%)",
    })

# Add CMAPreconditionedSHADE (Project 9): CMA metric learning + L_SHADE in whitened space
# Tests whether CMA preconditioning fixes L_SHADE's weakness on rotated/ill-conditioned functions
CMA_SHADE_CONFIGS = [
    ("CMA_L_SHADE_5", "CMA+L_SHADE (5%)", 0.05),
    ("CMA_L_SHADE_15", "CMA+L_SHADE (15%)", 0.15),
]
for algo_name, display_name, c_ratio in CMA_SHADE_CONFIGS:
    ALL_ALGORITHMS.append({
        "family": "Hybrid",
        "name": algo_name,
        "cma_ratio": c_ratio,
        "display_name": display_name,
    })


# Add CMAPreconditionedDE (Project 10): CMA metric learning + DE with configurable mutation geometry
# Tests whether benefit comes from mutation geometry, crossover space, or both
CMA_DE_CONFIGS = [
    ("CMA_DE_STANDARD_5", "CMA+DE standard (5%)", 0.05),
    ("CMA_DE_FULL_Y_5", "CMA+DE full_y (5%)", 0.05),
    ("CMA_DE_PRECOND_5", "CMA+DE precond (5%)", 0.05),
]
for algo_name, display_name, c_ratio in CMA_DE_CONFIGS:
    ALL_ALGORITHMS.append({
        "family": "Hybrid",
        "name": algo_name,
        "cma_ratio": c_ratio,
        "display_name": display_name,
    })


# Project 11 Experiment C: CMA+DE at higher budgets (resolving P10 inconclusiveness)
CMA_DE_EXTENDED_CONFIGS = [
    ("CMA_DE_STANDARD_15", "CMA+DE standard (15%)", 0.15),
    ("CMA_DE_FULL_Y_15", "CMA+DE full_y (15%)", 0.15),
    ("CMA_DE_PRECOND_15", "CMA+DE precond (15%)", 0.15),
    ("CMA_DE_STANDARD_30", "CMA+DE standard (30%)", 0.30),
    ("CMA_DE_FULL_Y_30", "CMA+DE full_y (30%)", 0.30),
    ("CMA_DE_PRECOND_30", "CMA+DE precond (30%)", 0.30),
]
for algo_name, display_name, c_ratio in CMA_DE_EXTENDED_CONFIGS:
    ALL_ALGORITHMS.append({
        "family": "Hybrid",
        "name": algo_name,
        "cma_ratio": c_ratio,
        "display_name": display_name,
    })


# Project 11 Experiment A: Active CMA+PSO (negative covariance updates)
ACTIVE_CMA_CONFIGS = [
    ("ActiveCMA_PSO_5", "ActiveCMA+PSO (5%)", 0.05),
    ("ActiveCMA_PSO_10", "ActiveCMA+PSO (10%)", 0.10),
    ("ActiveCMA_PSO_15", "ActiveCMA+PSO (15%)", 0.15),
]
for algo_name, display_name, c_ratio in ACTIVE_CMA_CONFIGS:
    ALL_ALGORITHMS.append({
        "family": "Hybrid",
        "name": algo_name,
        "cma_ratio": c_ratio,
        "display_name": display_name,
    })


# Project 11 Experiment B: Population sizing sweep
POP_SIZE_CONFIGS = [
    ("CMA_PSO_5_P30", "CMA+PSO p30 (5%)", 0.05),
    ("CMA_PSO_5_P50", "CMA+PSO p50 (5%)", 0.05),
    ("CMA_PSO_5_P200", "CMA+PSO p200 (5%)", 0.05),
]
for algo_name, display_name, c_ratio in POP_SIZE_CONFIGS:
    ALL_ALGORITHMS.append({
        "family": "Hybrid",
        "name": algo_name,
        "cma_ratio": c_ratio,
        "display_name": display_name,
    })


RUNTIME_SELECTION_CONFIGS = [
    ("RuntimeSel_default", "RuntimeSel (default)", 0.15),
    ("RuntimeSel_k5", "RuntimeSel (κ>5)", 0.15),
    ("RuntimeSel_k3", "RuntimeSel (κ>3)", 0.15),
    ("RuntimeSel_ent08", "RuntimeSel (ent<0.8)", 0.15),
    ("RuntimeSel_allPSO", "RuntimeSel (all-PSO)", 0.15),
]
for algo_name, display_name, c_ratio in RUNTIME_SELECTION_CONFIGS:
    ALL_ALGORITHMS.append({
        "family": "Hybrid",
        "name": algo_name,
        "cma_ratio": c_ratio,
        "display_name": display_name,
    })


# Project 13: PycmaCMAPSO — pycma CMA-ES Phase 1 + HPSO-TVAC Phase 2
# Tests external CMA engine (active CMA, optimal popsize) vs mealpy's internal CMA
PYCMA_CONFIGS = [
    ("PycmaCMA_PSO_5", "pycmaCMA+PSO (5%)", 0.05),
    ("PycmaCMA_PSO_5_P100", "pycmaCMA+PSO (5%,p100)", 0.05),
    ("PycmaCMA_PSO_10", "pycmaCMA+PSO (10%)", 0.10),
    ("PycmaCMA_PSO_15", "pycmaCMA+PSO (15%)", 0.15),
    ("PycmaCMA_PSO_15_P100", "pycmaCMA+PSO (15%,p100)", 0.15),
]
for algo_name, display_name, c_ratio in PYCMA_CONFIGS:
    ALL_ALGORITHMS.append({
        "family": "Hybrid",
        "name": algo_name,
        "cma_ratio": c_ratio,
        "display_name": display_name,
    })

# Project 14: PycmaRuntimeSelectionCMAPSO — pycma features + runtime Phase 2 selection
# Tests whether pycma's richer CMA features enable the decision tree to fire non-PSO paths
PYCMA_RUNTIMESEL_CONFIGS = [
    ("PycmaRtSel_default", "PycmaRtSel (k4)", 0.15),
    ("PycmaRtSel_k3", "PycmaRtSel (k3)", 0.15),
    ("PycmaRtSel_k5", "PycmaRtSel (k5)", 0.15),
    ("PycmaRtSel_allPSO", "PycmaRtSel (allPSO)", 0.15),
]
for algo_name, display_name, c_ratio in PYCMA_RUNTIMESEL_CONFIGS:
    ALL_ALGORITHMS.append({
        "family": "Hybrid",
        "name": algo_name,
        "cma_ratio": c_ratio,
        "display_name": display_name,
    })


# WindowedCMAPSO (Project 15): alternating CMA/PSO windows with warm-start
WINDOWED_CMA_CONFIGS = [
    ("WindowedCMA_w5_p20", "WindowedCMA (5,20)", 0.05),
    ("WindowedCMA_w10_p30", "WindowedCMA (10,30)", 0.05),
    ("WindowedCMA_w2_p8", "WindowedCMA (2,8)", 0.05),
    ("WindowedCMA_w5_p20_10", "WindowedCMA (5,20,10%)", 0.10),
]
for algo_name, display_name, c_ratio in WINDOWED_CMA_CONFIGS:
    ALL_ALGORITHMS.append({
        "family": "Hybrid",
        "name": algo_name,
        "cma_ratio": c_ratio,
        "display_name": display_name,
    })

# WindowedDDCMAPSO (Project 16): alternating DDCMA/PSO windows with state preservation
WINDOWED_DDCMA_CONFIGS = [
    ("WinDDCMA_w5_p20", "WinDDCMA (5,20,10%)", 0.10),
    ("WinDDCMA_w5_p30", "WinDDCMA (5,30,10%)", 0.10),
    ("WinDDCMA_w10_p30", "WinDDCMA (10,30,10%)", 0.10),
    ("WinDDCMA_w10_p20_15", "WinDDCMA (10,20,15%)", 0.15),
]
for algo_name, display_name, c_ratio in WINDOWED_DDCMA_CONFIGS:
    ALL_ALGORITHMS.append({
        "family": "Hybrid",
        "name": algo_name,
        "cma_ratio": c_ratio,
        "display_name": display_name,
    })


# Hard-mode uses a focused subset of 21 algorithms for discrimination
HARDMODE_ALGORITHMS = [
    # Tier 1: Algorithms to discriminate (15)
    {"family": "ES", "name": "BIPOP-CMA-ES", "cma_ratio": None},
    {"family": "Hybrid", "name": "CMAPreconditionedPSO", "cma_ratio": 0.02, "display_name": "CMA+PSO (2%)"},
    {"family": "Hybrid", "name": "CMAPreconditionedPSO", "cma_ratio": 0.05, "display_name": "CMA+PSO (5%)"},
    {"family": "Hybrid", "name": "CMAPreconditionedPSO", "cma_ratio": 0.10, "display_name": "CMA+PSO (10%)"},
    {"family": "Hybrid", "name": "CMAPreconditionedPSO", "cma_ratio": 0.15, "display_name": "CMA+PSO (15%)"},
    {"family": "Hybrid", "name": "AdaptiveCMAPSO", "cma_ratio": 0.30, "display_name": "AdaptiveCMA+PSO (≤30%)"},
    {"family": "Hybrid", "name": "AdaptiveCMAPSO", "cma_ratio": 0.50, "display_name": "AdaptiveCMA+PSO (≤50%)"},
    {"family": "Hybrid", "name": "ddCMA+PSO", "cma_ratio": 0.10, "display_name": "ddCMA+PSO (10%)"},
    {"family": "Hybrid", "name": "ddCMA+PSO", "cma_ratio": 0.50, "display_name": "ddCMA+PSO (50%)"},
    {"family": "pypop7", "name": "DDCMA", "cma_ratio": None},
    {"family": "Hybrid", "name": "WindowedCMA_w10_p30", "cma_ratio": 0.05, "display_name": "WindowedCMA (10,30)"},
    {"family": "Hybrid", "name": "WinDDCMA_w10_p20_15", "cma_ratio": 0.15, "display_name": "WinDDCMA (10,20,15%)"},
    {"family": "Hybrid", "name": "PycmaCMA_PSO_5", "cma_ratio": 0.05, "display_name": "pycmaCMA+PSO (5%)"},
    {"family": "Hybrid", "name": "SpectralCMAPSO_a0.0", "cma_ratio": 0.05, "display_name": "SpectralCMA+PSO (a=0.0)"},
    {"family": "Hybrid", "name": "CMA_L_SHADE_5", "cma_ratio": 0.05, "display_name": "CMA+L_SHADE (5%)"},
    # Tier 2: Reference baselines (6)
    {"family": "PSO", "name": "HPSO_TVAC", "cma_ratio": None},
    {"family": "PSO", "name": "OriginalPSO", "cma_ratio": None},
    {"family": "SHADE", "name": "L_SHADE", "cma_ratio": None},
    {"family": "SHADE", "name": "LSHADEcnEpSin", "cma_ratio": None},
    {"family": "DE", "name": "OriginalDE", "cma_ratio": None},
    {"family": "DE", "name": "JADE", "cma_ratio": None},
]

# Rerun suite: top affected mealpy CMA+PSO variants after epoch bug fix (P19 discovery)
# Tests only variants that went through run_mealpy() with the buggy epoch=_MAX_EPOCH.
# External-backend variants (ddCMA+PSO, xNES+PSO, EnsembleCMA) are NOT affected.
RERUN_ALGORITHMS = [
    # Core CMA+PSO at 4 budget ratios
    {"family": "Hybrid", "name": "CMAPreconditionedPSO", "cma_ratio": 0.05, "display_name": "CMA+PSO (5%)"},
    {"family": "Hybrid", "name": "CMAPreconditionedPSO", "cma_ratio": 0.10, "display_name": "CMA+PSO (10%)"},
    {"family": "Hybrid", "name": "CMAPreconditionedPSO", "cma_ratio": 0.15, "display_name": "CMA+PSO (15%)"},
    {"family": "Hybrid", "name": "CMAPreconditionedPSO", "cma_ratio": 0.20, "display_name": "CMA+PSO (20%)"},
    # P1: AdaptiveCMAPSO (positive result, convergence detection)
    {"family": "Hybrid", "name": "AdaptiveCMAPSO", "cma_ratio": 0.50, "display_name": "AdaptiveCMA+PSO (≤50%)"},
    # P8: SpectralCMAPSO (had a signature win on Elliptic)
    {"family": "Hybrid", "name": "SpectralCMAPSO_a0.0", "cma_ratio": 0.05, "display_name": "SpectralCMA+PSO (a=0.0)"},
    # P9: CMA+L_SHADE (positive with caveats)
    {"family": "Hybrid", "name": "CMA_L_SHADE_5", "cma_ratio": 0.05, "display_name": "CMA+L_SHADE (5%)"},
    # P13: PycmaCMAPSO (pycma-internal via mealpy class)
    {"family": "Hybrid", "name": "PycmaCMA_PSO_5", "cma_ratio": 0.05, "display_name": "pycmaCMA+PSO (5%)"},
    # P15: WindowedCMAPSO (alternating CMA/PSO windows)
    {"family": "Hybrid", "name": "WindowedCMA_w10_p30", "cma_ratio": 0.05, "display_name": "WindowedCMA (10,30)"},
    # Baselines (unaffected, needed for ranking comparison)
    {"family": "ES", "name": "BIPOP-CMA-ES", "cma_ratio": None},
    {"family": "pypop7", "name": "DDCMA", "cma_ratio": None},
    {"family": "PSO", "name": "HPSO_TVAC", "cma_ratio": None},
    {"family": "SHADE", "name": "L_SHADE", "cma_ratio": None},
    # Unaffected external hybrid (for comparison)
    {"family": "Hybrid", "name": "ddCMA+PSO", "cma_ratio": 0.50, "display_name": "ddCMA+PSO (50%)"},
]

# P19: Enforced budget-cap handoff + Phase-2 instrumentation
# Tests mealpy CMA and pycma (no BoundTransform) at 5 budget ratios
P19_ALGORITHMS = [
    # Mealpy CMA backend at 5 ratios
    {"family": "Hybrid", "name": "CMAPreconditionedPSO", "cma_ratio": 0.005, "display_name": "CapFirst_mealpy (0.5%)"},
    {"family": "Hybrid", "name": "CMAPreconditionedPSO", "cma_ratio": 0.01, "display_name": "CapFirst_mealpy (1%)"},
    {"family": "Hybrid", "name": "CMAPreconditionedPSO", "cma_ratio": 0.02, "display_name": "CapFirst_mealpy (2%)"},
    {"family": "Hybrid", "name": "CMAPreconditionedPSO", "cma_ratio": 0.05, "display_name": "CapFirst_mealpy (5%)"},
    {"family": "Hybrid", "name": "CMAPreconditionedPSO", "cma_ratio": 0.10, "display_name": "CapFirst_mealpy (10%)"},
    # Pycma CMA backend (no BoundTransform) at 5 ratios
    {"family": "Hybrid", "name": "CapFirstPycma", "cma_ratio": 0.005, "display_name": "CapFirst_pycma (0.5%)"},
    {"family": "Hybrid", "name": "CapFirstPycma", "cma_ratio": 0.01, "display_name": "CapFirst_pycma (1%)"},
    {"family": "Hybrid", "name": "CapFirstPycma", "cma_ratio": 0.02, "display_name": "CapFirst_pycma (2%)"},
    {"family": "Hybrid", "name": "CapFirstPycma", "cma_ratio": 0.05, "display_name": "CapFirst_pycma (5%)"},
    {"family": "Hybrid", "name": "CapFirstPycma", "cma_ratio": 0.10, "display_name": "CapFirst_pycma (10%)"},
    # Baselines
    {"family": "pypop7", "name": "DDCMA", "cma_ratio": None},
    {"family": "ES", "name": "BIPOP-CMA-ES", "cma_ratio": None},
]

# P20: Decoupled CMA/PSO population sizes — test whether giving CMA more
# iterations (via smaller internal population) improves transform quality.
P20_ALGORITHMS = [
    # DecoupledCMAPSO: cma_pop=15 (CMA-ES default at 50D) at 3 budgets
    {"family": "Hybrid", "name": "DecoupledCMA_p15", "cma_ratio": 0.10, "display_name": "Decoupled p15 (10%)"},
    {"family": "Hybrid", "name": "DecoupledCMA_p15", "cma_ratio": 0.20, "display_name": "Decoupled p15 (20%)"},
    {"family": "Hybrid", "name": "DecoupledCMA_p15", "cma_ratio": 0.30, "display_name": "Decoupled p15 (30%)"},
    # DecoupledCMAPSO: cma_pop=30 at 3 budgets
    {"family": "Hybrid", "name": "DecoupledCMA_p30", "cma_ratio": 0.10, "display_name": "Decoupled p30 (10%)"},
    {"family": "Hybrid", "name": "DecoupledCMA_p30", "cma_ratio": 0.20, "display_name": "Decoupled p30 (20%)"},
    {"family": "Hybrid", "name": "DecoupledCMA_p30", "cma_ratio": 0.30, "display_name": "Decoupled p30 (30%)"},
    # Direct comparison baseline
    {"family": "Hybrid", "name": "CMAPreconditionedPSO", "cma_ratio": 0.20, "display_name": "CMA+PSO (20%)"},
    # External baselines
    {"family": "ES", "name": "BIPOP-CMA-ES", "cma_ratio": None},
    {"family": "pypop7", "name": "DDCMA", "cma_ratio": None},
    {"family": "Hybrid", "name": "ddCMA+PSO", "cma_ratio": 0.50, "display_name": "ddCMA+PSO (50%)"},
    {"family": "PSO", "name": "HPSO_TVAC", "cma_ratio": None},
    {"family": "SHADE", "name": "L_SHADE", "cma_ratio": None},
]

# ── P20.5: Deep parameter sweep of DecoupledCMAPSO ─────────────────
P20_5_ALGORITHMS = [
    # Extended budget for P20 winner (p30): 30%, 40%, 50%
    {"family": "Hybrid", "name": "DecoupledCMA_p30", "cma_ratio": 0.30, "display_name": "Dp30 (30%)"},
    {"family": "Hybrid", "name": "DecoupledCMA_p30", "cma_ratio": 0.40, "display_name": "Dp30 (40%)"},
    {"family": "Hybrid", "name": "DecoupledCMA_p30", "cma_ratio": 0.50, "display_name": "Dp30 (50%)"},
    # Larger CMA populations: p40 at 30%, 50%
    {"family": "Hybrid", "name": "DecoupledCMA_p40", "cma_ratio": 0.30, "display_name": "Dp40 (30%)"},
    {"family": "Hybrid", "name": "DecoupledCMA_p40", "cma_ratio": 0.50, "display_name": "Dp40 (50%)"},
    # Larger CMA populations: p50 at 30%, 50%
    {"family": "Hybrid", "name": "DecoupledCMA_p50", "cma_ratio": 0.30, "display_name": "Dp50 (30%)"},
    {"family": "Hybrid", "name": "DecoupledCMA_p50", "cma_ratio": 0.50, "display_name": "Dp50 (50%)"},
    # Active CMA variants (reopened P11A)
    {"family": "Hybrid", "name": "DecoupledCMA_p30_active", "cma_ratio": 0.30, "display_name": "Dp30a (30%)"},
    {"family": "Hybrid", "name": "DecoupledCMA_p30_active", "cma_ratio": 0.50, "display_name": "Dp30a (50%)"},
    {"family": "Hybrid", "name": "DecoupledCMA_p40_active", "cma_ratio": 0.30, "display_name": "Dp40a (30%)"},
    {"family": "Hybrid", "name": "DecoupledCMA_p40_active", "cma_ratio": 0.50, "display_name": "Dp40a (50%)"},
    # Baselines
    {"family": "Hybrid", "name": "CMAPreconditionedPSO", "cma_ratio": 0.20, "display_name": "CMA+PSO (20%)"},
    {"family": "ES", "name": "BIPOP-CMA-ES", "cma_ratio": None},
    {"family": "pypop7", "name": "DDCMA", "cma_ratio": None},
    {"family": "Hybrid", "name": "ddCMA+PSO", "cma_ratio": 0.50, "display_name": "ddCMA+PSO (50%)"},
    {"family": "PSO", "name": "HPSO_TVAC", "cma_ratio": None},
    {"family": "SHADE", "name": "L_SHADE", "cma_ratio": None},
]

P21_ALGORITHMS = [
    # BIPOP+PSO variants (Phase 1: manual BIPOP restarts, Phase 2: HPSO-TVAC)
    {"family": "Hybrid", "name": "BIPOP+PSO", "cma_ratio": 0.30, "display_name": "BIPOP+PSO (30%)"},
    {"family": "Hybrid", "name": "BIPOP+PSO", "cma_ratio": 0.50, "display_name": "BIPOP+PSO (50%)"},
    {"family": "Hybrid", "name": "BIPOP+PSO", "cma_ratio": 0.70, "display_name": "BIPOP+PSO (70%)"},
    # IPOP+PSO variant (increasing-population restarts only)
    {"family": "Hybrid", "name": "IPOP+PSO", "cma_ratio": 0.50, "display_name": "IPOP+PSO (50%)"},
    # Baselines
    {"family": "ES", "name": "BIPOP-CMA-ES", "cma_ratio": None},
    {"family": "pypop7", "name": "DDCMA", "cma_ratio": None},
    {"family": "Hybrid", "name": "DecoupledCMA_p50", "cma_ratio": 0.50, "display_name": "Dp50 (50%)"},
    {"family": "Hybrid", "name": "ddCMA+PSO", "cma_ratio": 0.50, "display_name": "ddCMA+PSO (50%)"},
    {"family": "Hybrid", "name": "CMAPreconditionedPSO", "cma_ratio": 0.20, "display_name": "CMA+PSO (20%)"},
    {"family": "PSO", "name": "HPSO_TVAC", "cma_ratio": None},
    {"family": "SHADE", "name": "L_SHADE", "cma_ratio": None},
]

# P22: Block-Diagonal / Subspace-Aware Whitening for Hybrid Functions
# Tests whether block-diagonal whitening (detecting variable subspace structure
# from CMA covariance) helps CMA+PSO hybrids on hard-mode hybrid functions.
P22_ALGORITHMS = []
for _tau in [0.1, 0.2, 0.3]:
    for _bcap in [10, 20, 50]:
        P22_ALGORITHMS.append({
            "family": "Hybrid", "name": "BlockDiagCMA+PSO", "cma_ratio": 0.02,
            "tau": _tau, "block_cap": _bcap,
            "display_name": f"BlockDiag t{_tau} b{_bcap}",
        })
P22_ALGORITHMS.extend([
    {"family": "pypop7", "name": "DDCMA", "cma_ratio": None},
    {"family": "ES", "name": "BIPOP-CMA-ES", "cma_ratio": None},
    {"family": "Hybrid", "name": "CapFirstPycma", "cma_ratio": 0.02, "display_name": "CMA+PSO (2%)"},
])

# P24: Pilot-Run Portfolio Selection
# Tests whether running BIPOP + DDCMA pilots and selecting the winner
# can beat either algorithm alone across the union of both suites.
P24_ALGORITHMS = []
for _pb in [5000, 10000]:
    for _margin in [0.0, 0.05, 0.10]:
        P24_ALGORITHMS.append({
            "family": "Portfolio", "name": "PilotPortfolio", "cma_ratio": None,
            "pilot_budget": _pb, "margin": _margin,
            "display_name": f"Portfolio p{_pb // 1000}k d{int(_margin * 100)}%",
        })
P24_ALGORITHMS.extend([
    {"family": "ES", "name": "BIPOP-CMA-ES", "cma_ratio": None},
    {"family": "pypop7", "name": "DDCMA", "cma_ratio": None},
    {"family": "Hybrid", "name": "CapFirstPycma", "cma_ratio": 0.02, "display_name": "CMA+PSO (2%)"},
])

# P25: TopDE Screening — 3 competition-grade DE candidates on hard-mode suite
P25_ALGORITHMS = [
    # DE candidates
    {"family": "SHADE", "name": "L_SHADE_SF001", "cma_ratio": None, "display_name": "L_SHADE (σF=0.01)"},
    {"family": "DE", "name": "L-SRTDE", "cma_ratio": None},
    {"family": "DE", "name": "mLSHADE-RL-lite", "cma_ratio": None},
    # Portfolio baselines
    {"family": "ES", "name": "BIPOP-CMA-ES", "cma_ratio": None},
    {"family": "pypop7", "name": "DDCMA", "cma_ratio": None},
    {"family": "Hybrid", "name": "CapFirstPycma", "cma_ratio": 0.02, "display_name": "CMA+PSO (2%)"},
    # DE reference points
    {"family": "SHADE", "name": "L_SHADE", "cma_ratio": None},
    {"family": "SHADE", "name": "LSHADEcnEpSin", "cma_ratio": None},
]

# P26: Portfolio-3 (Three-Arm Pilot Selection)
# Extends P24's 2-arm portfolio to include mLSHADE-RL-lite as a third arm.
P26_ALGORITHMS = []
for _pb in [3000, 5000]:
    for _margin in [0.0, 0.05]:
        P26_ALGORITHMS.append({
            "family": "Portfolio", "name": "PilotPortfolio3", "cma_ratio": None,
            "pilot_budget": _pb, "margin": _margin,
            "display_name": f"Portfolio-3 p{_pb // 1000}k d{int(_margin * 100)}%",
        })
# 2-arm baseline (P24 winner)
P26_ALGORITHMS.append({
    "family": "Portfolio", "name": "PilotPortfolio", "cma_ratio": None,
    "pilot_budget": 5000, "margin": 0.0,
    "display_name": "Portfolio-2 p5k d0%",
})
P26_ALGORITHMS.extend([
    {"family": "ES", "name": "BIPOP-CMA-ES", "cma_ratio": None},
    {"family": "pypop7", "name": "DDCMA", "cma_ratio": None},
    {"family": "DE", "name": "mLSHADE-RL-lite", "cma_ratio": None},
])

# P28: Stagnation-Switching Portfolio-3
# Extends Portfolio-3 with post-hoc stagnation detection and switching.
P28_ALGORITHMS = []
for _thresh in [0.005, 0.01, 0.02]:
    for _check in [0.25, 0.50]:
        P28_ALGORITHMS.append({
            "family": "Portfolio", "name": "StagnPort3", "cma_ratio": None,
            "pilot_budget": 3000, "margin": 0.0,
            "stag_threshold": _thresh, "stag_window_frac": 0.10,
            "first_check_frac": _check,
            "display_name": (f"StagnPort3 t{_thresh} "
                             f"w10% c{int(_check * 100)}%"),
        })
# Portfolio-3 baseline (P26 winner)
P28_ALGORITHMS.append({
    "family": "Portfolio", "name": "PilotPortfolio3", "cma_ratio": None,
    "pilot_budget": 3000, "margin": 0.0,
    "display_name": "Portfolio-3 p3k d0%",
})
P28_ALGORITHMS.extend([
    {"family": "ES", "name": "BIPOP-CMA-ES", "cma_ratio": None},
    {"family": "pypop7", "name": "DDCMA", "cma_ratio": None},
    {"family": "DE", "name": "mLSHADE-RL-lite", "cma_ratio": None},
])


# P29: Adaptive pilot portfolio — interleaved batched pilots with early stopping
P29_ALGORITHMS = []
for _min_p in [500]:
    for _max_p in [2000, 3000]:
        for _ratio in [0.7, 0.8]:
            P29_ALGORITHMS.append({
                "family": "Portfolio", "name": "AdaptPilot3", "cma_ratio": None,
                "pilot_budget": _min_p, "margin": _max_p,  # reuse: argv[10]=min, argv[11]=max
                "stag_threshold": 500,  # reuse: argv[12]=step_size
                "stag_window_frac": _ratio,  # reuse: argv[13]=stop_ratio
                "display_name": (f"AdaptPilot3 min{_min_p} max{_max_p} "
                                 f"s500 r{_ratio}"),
            })
# Portfolio-3 baseline (P26 winner)
P29_ALGORITHMS.append({
    "family": "Portfolio", "name": "PilotPortfolio3", "cma_ratio": None,
    "pilot_budget": 3000, "margin": 0.0,
    "display_name": "Portfolio-3 p3k d0%",
})
P29_ALGORITHMS.extend([
    {"family": "ES", "name": "BIPOP-CMA-ES", "cma_ratio": None},
    {"family": "pypop7", "name": "DDCMA", "cma_ratio": None},
    {"family": "DE", "name": "mLSHADE-RL-lite", "cma_ratio": None},
])


# P30: Heterogeneous BIPOP with mixed CMA/DE restarts
P30_ALGORITHMS = []
for _sched in ["round_robin", "cma_first", "de_heavy"]:
    P30_ALGORITHMS.append({
        "family": "ES", "name": "HeteroBIPOP", "cma_ratio": None,
        "tau": _sched, "block_cap": 9,  # reuse: argv[10]=schedule, argv[11]=max_restarts
        "display_name": f"HeteroBIPOP {_sched} r9",
    })
# Additional config: round_robin with fewer max restarts
P30_ALGORITHMS.append({
    "family": "ES", "name": "HeteroBIPOP", "cma_ratio": None,
    "tau": "round_robin", "block_cap": 5,
    "display_name": "HeteroBIPOP round_robin r5",
})
# Baselines
P30_ALGORITHMS.append({
    "family": "Portfolio", "name": "PilotPortfolio3", "cma_ratio": None,
    "pilot_budget": 3000, "margin": 0.0,
    "display_name": "Portfolio-3 p3k d0%",
})
P30_ALGORITHMS.extend([
    {"family": "ES", "name": "BIPOP-CMA-ES", "cma_ratio": None},
    {"family": "pypop7", "name": "DDCMA", "cma_ratio": None},
    {"family": "DE", "name": "mLSHADE-RL-lite", "cma_ratio": None},
])


# ---- P31: DDCMA + mLSHADE-RL sequential hybrid ----
P31_ALGORITHMS = []
for _cr in [0.10, 0.20, 0.30]:
    P31_ALGORITHMS.append({
        "family": "Hybrid", "name": "DDCMA+mLSH", "cma_ratio": _cr,
        "display_name": f"DDCMA+mLSH {int(_cr * 100)}%",
    })
# Baselines/references
P31_ALGORITHMS.extend([
    {"family": "Portfolio", "name": "PilotPortfolio3", "cma_ratio": None,
     "pilot_budget": 3000, "margin": 0.0,
     "display_name": "Portfolio-3 p3k d0%"},
    {"family": "ES", "name": "BIPOP-CMA-ES", "cma_ratio": None},
    {"family": "pypop7", "name": "DDCMA", "cma_ratio": None},
    {"family": "DE", "name": "mLSHADE-RL-lite", "cma_ratio": None},
    {"family": "ES", "name": "CMA-ES", "cma_ratio": None},
])


# ---- P32: 4-Arm Portfolio ----
P32_ALGORITHMS = [
    {"family": "Portfolio", "name": "PilotPortfolio4", "cma_ratio": None,
     "pilot_budget": 2000, "margin": 0.0,
     "display_name": "Portfolio-4 p2k d0%"},
    {"family": "Portfolio", "name": "PilotPortfolio4", "cma_ratio": None,
     "pilot_budget": 3000, "margin": 0.0,
     "display_name": "Portfolio-4 p3k d0%"},
    # Baselines/references
    {"family": "Portfolio", "name": "PilotPortfolio3", "cma_ratio": None,
     "pilot_budget": 3000, "margin": 0.0,
     "display_name": "Portfolio-3 p3k d0%"},
    {"family": "ES", "name": "BIPOP-CMA-ES", "cma_ratio": None},
    {"family": "pypop7", "name": "DDCMA", "cma_ratio": None},
    {"family": "DE", "name": "mLSHADE-RL-lite", "cma_ratio": None},
    {"family": "Hybrid", "name": "DDCMA+mLSH", "cma_ratio": 0.20,
     "display_name": "DDCMA+mLSH 20%"},
]


# ---- P33: Projected pilot portfolio ----
P33_ALGORITHMS = []
for _kt in [50, 100, 500]:
    P33_ALGORITHMS.append({
        "family": "Portfolio", "name": "ProjPort3", "cma_ratio": None,
        "tau": 1500, "block_cap": 0,  # reuse: argv[10]=pilot_budget, argv[11]=proj_dim (0=auto)
        "stag_threshold": float(_kt),  # argv[12]=kappa_threshold
        "display_name": f"ProjPort3 k{_kt} p1500",
    })
# Baselines
P33_ALGORITHMS.extend([
    {"family": "Portfolio", "name": "PilotPortfolio3", "cma_ratio": None,
     "pilot_budget": 3000, "margin": 0.0,
     "display_name": "Portfolio-3 p3k d0%"},
    {"family": "ES", "name": "BIPOP-CMA-ES", "cma_ratio": None},
    {"family": "pypop7", "name": "DDCMA", "cma_ratio": None},
    {"family": "DE", "name": "mLSHADE-RL-lite", "cma_ratio": None},
])


# ---- P34: Online whitened mLSHADE-RL ----
P34_ALGORITHMS = []
for _uf, _ea in [(25, 0.3), (50, 0.3), (25, 0.1), (25, 0.5)]:
    P34_ALGORITHMS.append({
        "family": "DE", "name": "WhitenMLSH", "cma_ratio": None,
        "tau": _uf, "block_cap": 100,
        "stag_threshold": _ea, "stag_window_frac": 100,
        "display_name": f"WhitenMLSH f{_uf} a{_ea}",
    })
# Baselines
P34_ALGORITHMS.extend([
    {"family": "DE", "name": "mLSHADE-RL-lite", "cma_ratio": None},
    {"family": "pypop7", "name": "DDCMA", "cma_ratio": None},
    {"family": "ES", "name": "BIPOP-CMA-ES", "cma_ratio": None},
])

# P35: Heavy-Tailed DDCMA (HT-DDCMA)
# Replace Gaussian sampling in DDCMA with mixture of Gaussian + Student-t.
# tau = ht_prob, block_cap = ht_df (reuse existing argv pass-through)
P35_ALGORITHMS = []
for _hp, _hdf in [(0.1, 3), (0.1, 1), (0.2, 3), (0.05, 5)]:
    P35_ALGORITHMS.append({
        "family": "pypop7", "name": "HT-DDCMA", "cma_ratio": None,
        "tau": _hp, "block_cap": _hdf,
        "display_name": f"HT-DDCMA p{_hp} df{_hdf}",
    })
# Baselines
P35_ALGORITHMS.extend([
    {"family": "pypop7", "name": "DDCMA", "cma_ratio": None},
    {"family": "ES", "name": "BIPOP-CMA-ES", "cma_ratio": None},
    {"family": "DE", "name": "mLSHADE-RL-lite", "cma_ratio": None},
    {"family": "Portfolio", "name": "PilotPortfolio3", "cma_ratio": None,
     "pilot_budget": 3000, "margin": 0.0,
     "display_name": "Portfolio-3 p3k d0%"},
])

# P36: Sample-Reuse DDCMA (SR-DDCMA)
# Supplementary covariance update from past buffered generations.
# tau = buffer_k, block_cap = weight_clip (reuse existing argv pass-through)
P36_ALGORITHMS = []
for _bk, _wc in [(3, 10), (5, 10), (10, 50)]:
    P36_ALGORITHMS.append({
        "family": "pypop7", "name": "SR-DDCMA", "cma_ratio": None,
        "tau": _bk, "block_cap": _wc,
        "display_name": f"SR-DDCMA K{_bk} clip{_wc}",
    })
# Baselines
P36_ALGORITHMS.extend([
    {"family": "pypop7", "name": "DDCMA", "cma_ratio": None},
    {"family": "ES", "name": "BIPOP-CMA-ES", "cma_ratio": None},
    {"family": "DE", "name": "mLSHADE-RL-lite", "cma_ratio": None},
    {"family": "Portfolio", "name": "PilotPortfolio3", "cma_ratio": None,
     "pilot_budget": 3000, "margin": 0.0,
     "display_name": "Portfolio-3 p3k d0%"},
])


# P38: Cooperative Coevolution DDCMA
P38_ALGORITHMS = []
# Random grouping configs
for _gs in [5, 10]:
    P38_ALGORITHMS.append({
        "family": "pypop7", "name": "CC-DDCMA-RG", "cma_ratio": None,
        "tau": _gs, "block_cap": 15,  # tau=group_size, block_cap=n_cycles
        "display_name": f"CC-DDCMA RG g{_gs}",
    })
# Differential grouping config
P38_ALGORITHMS.append({
    "family": "pypop7", "name": "CC-DDCMA-DG", "cma_ratio": None,
    "tau": 15, "block_cap": 0,  # tau=n_cycles
    "display_name": "CC-DDCMA DG",
})
# Baselines
P38_ALGORITHMS.extend([
    {"family": "pypop7", "name": "DDCMA", "cma_ratio": None},
    {"family": "ES", "name": "BIPOP-CMA-ES", "cma_ratio": None},
    {"family": "DE", "name": "mLSHADE-RL-lite", "cma_ratio": None},
    {"family": "Portfolio", "name": "PilotPortfolio3", "cma_ratio": None,
     "pilot_budget": 3000, "margin": 0.0,
     "display_name": "Portfolio-3 p3k d0%"},
])


# P41+P42: Learning-curve portfolio selector configs
P41_ALGORITHMS = [
    # Curve portfolio configs
    {"family": "Portfolio", "name": "CurvePortfolio3", "cma_ratio": None,
     "tau": 3000, "block_cap": 15000,  # tau=initial_pilot, block_cap=extend_cap
     "display_name": "CurvePort3 p3k ext15k"},
    {"family": "Portfolio", "name": "CurvePortfolio3", "cma_ratio": None,
     "tau": 3000, "block_cap": 5000,  # Minimal extension
     "display_name": "CurvePort3 p3k ext5k"},
    # Baselines for comparison
    {"family": "pypop7", "name": "DDCMA", "cma_ratio": None},
    {"family": "ES", "name": "BIPOP-CMA-ES", "cma_ratio": None},
    {"family": "DE", "name": "mLSHADE-RL-lite", "cma_ratio": None},
    {"family": "Portfolio", "name": "PilotPortfolio3", "cma_ratio": None,
     "pilot_budget": 3000, "margin": 0.0,
     "display_name": "Portfolio-3 p3k d0%"},
    {"family": "Portfolio", "name": "AdaptPilot3", "cma_ratio": None,
     "pilot_budget": 500, "margin": 3000,  # min_pilot=500, max_pilot=3000
     "display_name": "AdaptPilot3 min500 max3k"},
]

P44_ALGORITHMS = [
    # Inheritance portfolio configs
    {"family": "Portfolio", "name": "InheritPortfolio3", "cma_ratio": None,
     "pilot_budget": 3000, "margin": 0.0,
     "display_name": "InheritPort3 p3k d0%"},
    {"family": "Portfolio", "name": "InheritPortfolio3", "cma_ratio": None,
     "pilot_budget": 5000, "margin": 0.0,
     "display_name": "InheritPort3 p5k d0%"},
    # Baselines for comparison
    {"family": "pypop7", "name": "DDCMA", "cma_ratio": None},
    {"family": "ES", "name": "BIPOP-CMA-ES", "cma_ratio": None},
    {"family": "DE", "name": "mLSHADE-RL-lite", "cma_ratio": None},
    {"family": "Portfolio", "name": "PilotPortfolio3", "cma_ratio": None,
     "pilot_budget": 3000, "margin": 0.0,
     "display_name": "Portfolio-3 p3k d0%"},
    {"family": "Portfolio", "name": "AdaptPilot3", "cma_ratio": None,
     "pilot_budget": 500, "margin": 3000,
     "display_name": "AdaptPilot3 min500 max3k"},
]

P46_ALGORITHMS = [
    # Tabu-restart DDCMA configs
    {"family": "pypop7", "name": "TabuDDCMA", "cma_ratio": None,
     "tau": 0.1, "block_cap": 0,  # tau=coverage, block_cap=inherit (0=False)
     "display_name": "TabuDDCMA c0.1"},
    {"family": "pypop7", "name": "TabuDDCMA", "cma_ratio": None,
     "tau": 0.3, "block_cap": 0,
     "display_name": "TabuDDCMA c0.3"},
    {"family": "pypop7", "name": "TabuDDCMA", "cma_ratio": None,
     "tau": 0.1, "block_cap": 1,  # inherit=True
     "display_name": "TabuDDCMA c0.1 inh"},
    # Baselines
    {"family": "pypop7", "name": "DDCMA", "cma_ratio": None},
    {"family": "ES", "name": "BIPOP-CMA-ES", "cma_ratio": None},
    {"family": "DE", "name": "mLSHADE-RL-lite", "cma_ratio": None},
    {"family": "Portfolio", "name": "PilotPortfolio3", "cma_ratio": None,
     "pilot_budget": 3000, "margin": 0.0,
     "display_name": "Portfolio-3 p3k d0%"},
]

P47_ALGORITHMS = [
    # BIPOP-DDCMA
    {"family": "pypop7", "name": "BIPOP-DDCMA", "cma_ratio": None},
    # Tabu-DDCMA (best from P46 — will update after P46 results)
    {"family": "pypop7", "name": "TabuDDCMA", "cma_ratio": None,
     "tau": 0.1, "block_cap": 0,
     "display_name": "TabuDDCMA c0.1"},
    # Baselines
    {"family": "pypop7", "name": "DDCMA", "cma_ratio": None},
    {"family": "ES", "name": "BIPOP-CMA-ES", "cma_ratio": None},
    {"family": "DE", "name": "mLSHADE-RL-lite", "cma_ratio": None},
    {"family": "Portfolio", "name": "PilotPortfolio3", "cma_ratio": None,
     "pilot_budget": 3000, "margin": 0.0,
     "display_name": "Portfolio-3 p3k d0%"},
]

P48_ALGORITHMS = [
    # MMES — Mixture Model-based ES
    {"family": "pypop7", "name": "MMES", "cma_ratio": None},
    # LMCMA — Limited-Memory CMA (large-scale variant)
    {"family": "pypop7", "name": "LMCMA", "cma_ratio": None},
    # Baselines
    {"family": "pypop7", "name": "DDCMA", "cma_ratio": None},
    {"family": "ES", "name": "BIPOP-CMA-ES", "cma_ratio": None},
    {"family": "DE", "name": "mLSHADE-RL-lite", "cma_ratio": None},
    {"family": "Portfolio", "name": "PilotPortfolio3", "cma_ratio": None,
     "pilot_budget": 3000, "margin": 0.0,
     "display_name": "Portfolio-3 p3k d0%"},
]


P49_ALGORITHMS = [
    # Hedged Portfolio: top-2 pilot performers run in main phase
    {"family": "Portfolio", "name": "HedgePortfolio3", "cma_ratio": None,
     "pilot_budget": 3000, "margin": 0.7,
     "display_name": "HedgePort3 p3k a70"},
    {"family": "Portfolio", "name": "HedgePortfolio3", "cma_ratio": None,
     "pilot_budget": 3000, "margin": 0.8,
     "display_name": "HedgePort3 p3k a80"},
    {"family": "Portfolio", "name": "HedgePortfolio3", "cma_ratio": None,
     "pilot_budget": 3000, "margin": 0.5,
     "display_name": "HedgePort3 p3k a50"},
    # Baselines
    {"family": "pypop7", "name": "DDCMA", "cma_ratio": None},
    {"family": "ES", "name": "BIPOP-CMA-ES", "cma_ratio": None},
    {"family": "DE", "name": "mLSHADE-RL-lite", "cma_ratio": None},
    {"family": "Portfolio", "name": "PilotPortfolio3", "cma_ratio": None,
     "pilot_budget": 3000, "margin": 0.0,
     "display_name": "Portfolio-3 p3k d0%"},
]


def _run_subprocess_job(algo_name, family, bf_index, max_fe, seed, cma_ratio=None,
                        display_name=None, n_ensembles=None, suite=None,
                        tau=None, block_cap=None,
                        pilot_budget=None, margin=None,
                        stag_threshold=None, stag_window_frac=None,
                        first_check_frac=None):
    """
    Run a single benchmark job in a subprocess.

    Returns:
        dict with result fields, or dict with error status.
    """
    cmd = [
        sys.executable, _WORKER_SCRIPT,
        algo_name, family, str(bf_index), str(max_fe), str(seed),
    ]
    if cma_ratio is not None:
        cmd.append(str(cma_ratio)) # Add cma_ratio as an additional argument
    if n_ensembles is not None:
        if cma_ratio is None:
            cmd.append("0")  # placeholder for cma_ratio positional arg
        cmd.append(str(n_ensembles))

    # Pass suite name to worker (argv positions: 6=cma_ratio, 7=n_ensembles, 8=ndim, 9=suite)
    # cmd layout: [python, script, algo, family, bf_idx, max_fe, seed, ...]
    # argv:        [0]     [1]     [2]    [3]     [4]     [5]    [6]   [7]  [8]   [9]  [10]  [11]
    if suite and suite != "standard":
        # Pad to ensure argv[6] (cma_ratio) and argv[7] (n_ensembles) exist
        while len(cmd) < 9:  # 9 = python + script + 7 positional args through n_ensembles
            cmd.append("0")
        cmd.append(str(NDIM))  # argv[8]: ndim
        cmd.append(suite)       # argv[9]: suite name
        # argv[10]: tau/pilot_budget, argv[11]: block_cap/margin
        # (P22 uses tau/block_cap, P24 uses pilot_budget/margin — mutually exclusive)
        if tau is not None:
            cmd.append(str(tau))
            cmd.append(str(block_cap if block_cap is not None else 20))
        elif pilot_budget is not None:
            cmd.append(str(pilot_budget))
            cmd.append(str(margin if margin is not None else 0.05))
            # P28 stagnation params: argv[12], argv[13], argv[14]
            if stag_threshold is not None:
                cmd.append(str(stag_threshold))
                cmd.append(str(stag_window_frac if stag_window_frac is not None else 0.10))
                cmd.append(str(first_check_frac if first_check_frac is not None else 0.25))

    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=3600,  # 1 hour timeout per job
        )
        # Parse the __RESULT__ line from stdout
        for line in proc.stdout.splitlines():
            if line.startswith("__RESULT__"):
                result = json.loads(line[len("__RESULT__"):])
                if display_name: # Use display_name if provided
                    result["algorithm"] = display_name
                return result

        # No result line found
        return {
            "algorithm": display_name if display_name else algo_name,
            "family": family,
            "status": f"ERROR: no result in output. stderr: {proc.stderr[-500:] if proc.stderr else 'none'}",
            "max_fe": max_fe,
            "ndim": NDIM,
        }
    except subprocess.TimeoutExpired:
        return {
            "algorithm": display_name if display_name else algo_name,
            "family": family,
            "status": "ERROR: subprocess timed out (1h)",
            "max_fe": max_fe,
            "ndim": NDIM,
        }
    except Exception as e:
        return {
            "algorithm": display_name if display_name else algo_name,
            "family": family,
            "status": f"ERROR: {type(e).__name__}: {e}",
            "max_fe": max_fe,
            "ndim": NDIM,
        }


def _load_existing_results(output_dir):
    """Load existing raw_results.csv and return DataFrame + set of completed keys."""
    raw_path = Path(output_dir) / "raw_results.csv"
    if raw_path.exists():
        df = read_csv(raw_path)
        completed = set()
        for _, row in df.iterrows():
            key = (row["algorithm"], row["function"], int(row["trial"]))
            completed.add(key)
        print(f"Loaded {len(df)} existing results ({len(completed)} unique combos)")
        return df, completed
    return DataFrame(), set()


def run_benchmark(max_fe, n_trials, output_dir, n_jobs=4, seed_base=42,
                  incremental=True, suite="standard"):
    """
    Run all algorithms against all benchmark functions with a fixed NFE budget.

    Each job runs in a separate subprocess for full memory isolation.

    Args:
        max_fe: Maximum number of function evaluations per run.
        n_trials: Number of independent trials per (algorithm, function) pair.
        output_dir: Directory to save results.
        n_jobs: Number of parallel subprocess workers.
        seed_base: Base seed for reproducibility.
        incremental: If True, skip already-completed (algo, func, trial) combos.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load existing results for incremental mode
    existing_df = DataFrame()
    completed = set()
    if incremental:
        existing_df, completed = _load_existing_results(output_dir)

    # Build all jobs
    jobs = []
    skipped = 0
    for trial in range(1, n_trials + 1):
        for bf_idx, bf in enumerate(BENCHMARK_FUNCTIONS):
            seed = seed_base + trial * 1000 + hash(bf.name) % 1000

            # CMA-ES job (always "CMA-ES")
            key = ("CMA-ES", bf.name, trial)
            if key in completed:
                skipped += 1
            else:
                jobs.append({
                    "trial": trial,
                    "algo_name": "CMA-ES",
                    "family": "CMA-ES",
                    "bf_index": bf_idx,
                    "bf_name": bf.name,
                    "max_fe": max_fe,
                    "seed": seed,
                    "cma_ratio": None, # CMA-ES doesn't use this
                    "display_name": "CMA-ES",
                })

            # Mealpy algorithm jobs from ALL_ALGORITHMS
            for algo_spec in ALL_ALGORITHMS:
                algo_name = algo_spec["name"]
                family = algo_spec["family"]
                cma_ratio = algo_spec["cma_ratio"]
                display_name = algo_spec.get("display_name", algo_name) # Use display_name for key

                key = (display_name, bf.name, trial)
                if key in completed:
                    skipped += 1
                else:
                    job = {
                        "trial": trial,
                        "algo_name": algo_name,
                        "family": family,
                        "bf_index": bf_idx,
                        "bf_name": bf.name,
                        "max_fe": max_fe,
                        "seed": seed,
                        "cma_ratio": cma_ratio,
                        "display_name": display_name,
                    }
                    if algo_spec.get("n_ensembles") is not None:
                        job["n_ensembles"] = algo_spec["n_ensembles"]
                    if algo_spec.get("tau") is not None:
                        job["tau"] = algo_spec["tau"]
                        job["block_cap"] = algo_spec.get("block_cap", 20)
                    if algo_spec.get("pilot_budget") is not None:
                        job["pilot_budget"] = algo_spec["pilot_budget"]
                        job["margin"] = algo_spec.get("margin", 0.05)
                    if algo_spec.get("stag_threshold") is not None:
                        job["stag_threshold"] = algo_spec["stag_threshold"]
                        job["stag_window_frac"] = algo_spec.get("stag_window_frac", 0.10)
                        job["first_check_frac"] = algo_spec.get("first_check_frac", 0.25)
                    jobs.append(job)

    if skipped > 0:
        print(f"Incremental mode: skipping {skipped} already-completed jobs")

    if len(jobs) == 0:
        print("All jobs already completed. Use --no-incremental to force re-run.")
        if len(existing_df) > 0:
            summary = _build_summary(existing_df)
            print_summary_table(summary)
        return existing_df, _build_summary(existing_df) if len(existing_df) > 0 else DataFrame()

    total_runs = len(jobs)
    print(f"Dispatching {total_runs} new jobs across {n_jobs} subprocess workers...")

    # Execute all jobs via subprocess isolation using ThreadPoolExecutor
    new_results = []
    completed_count = 0
    error_count = 0

    with ThreadPoolExecutor(max_workers=n_jobs) as executor:
        future_to_job = {}
        for job in jobs:
            future = executor.submit(
                _run_subprocess_job,
                job["algo_name"], job["family"],
                job["bf_index"], job["max_fe"], job["seed"],
                job["cma_ratio"], job["display_name"],
                job.get("n_ensembles"),
                suite,
                job.get("tau"),
                job.get("block_cap"),
                job.get("pilot_budget"),
                job.get("margin"),
                job.get("stag_threshold"),
                job.get("stag_window_frac"),
                job.get("first_check_frac"),
            )
            future_to_job[future] = job

        for future in as_completed(future_to_job):
            job = future_to_job[future]
            result = future.result()
            completed_count += 1
            desc = f"Trial {job['trial']} | {job['display_name']} | {job['bf_name']}"

            if result.get("status") == "OK":
                result["trial"] = job["trial"]
                new_results.append(result)
                print(f"  [{completed_count}/{total_runs}] {desc:<60} "
                      f"fitness={result['best_fitness']:>15.6f} | "
                      f"nfe={result['nfe_used']:<7} | {result['time_seconds']:.1f}s")
            else:
                error_count += 1
                status = result.get("status", "UNKNOWN ERROR")
                print(f"  [{completed_count}/{total_runs}] {desc:<60} {status}")

    if error_count > 0:
        print(f"\n{error_count} jobs failed out of {total_runs}")

    # Combine with existing results
    new_df = DataFrame(new_results)
    if len(existing_df) > 0 and len(new_df) > 0:
        df = pd.concat([existing_df, new_df], ignore_index=True)
    elif len(new_df) > 0:
        df = new_df
    else:
        df = existing_df

    if len(df) > 0:
        raw_path = output_dir / "raw_results.csv"
        df.to_csv(raw_path, index=False)
        print(f"\nRaw results saved to {raw_path} ({len(df)} total rows)")

        # Summary statistics
        summary = _build_summary(df)
        summary_path = output_dir / "summary.csv"
        summary.to_csv(summary_path, index=False)
        print(f"Summary saved to {summary_path}")

        # Print compact table
        print_summary_table(summary)

        return df, summary

    return df, DataFrame()


def _build_summary(df):
    """Build summary statistics from raw results."""
    # Ensure 'cma_ratio' is included in groupby if it exists, for CMAPreconditionedPSO variants
    if "cma_ratio" in df.columns:
        # For non-CMA+PSO, cma_ratio might be NaN or None. We want to treat 'CMA+PSO (X%)' as distinct algorithms.
        # The 'algorithm' column already contains the full descriptive name.
        group_cols = ["function", "bbob_id", "difficulty_class", "family", "algorithm"]
    else:
        group_cols = ["function", "bbob_id", "difficulty_class", "family", "algorithm"]

    summary = (
        df.groupby(group_cols)
        ["best_fitness"]
        .agg(["mean", "std", "min"])
        .reset_index()
    )
    summary.columns = group_cols + ["mean_fitness", "std_fitness", "best_fitness"]
    return summary


def print_summary_table(summary):
    """Print a readable comparison table with CMA-ES gap."""
    print("\n" + "=" * 140)
    print("BENCHMARK RESULTS SUMMARY (mean fitness, lower is better)")
    print("=" * 140)

    functions = summary["function"].unique()
    algorithms = summary["algorithm"].unique()
    # Sort algorithms for consistent display, with CMA-ES first
    def custom_algo_sort_key(algo_name):
        if algo_name == "CMA-ES":
            return "000_CMA-ES" # Ensures CMA-ES is first
        if algo_name.startswith("CMA+PSO"):
            # Extract ratio for sorting CMA+PSO variants numerically
            try:
                ratio_str = algo_name.split('(')[1][:-2] # e.g., "15" from "CMA+PSO (15%)"
                return f"001_CMA+PSO_{float(ratio_str):03.0f}" # Sort by ratio
            except (IndexError, ValueError):
                return f"001_CMA+PSO_Unknown"
        return f"002_{algo_name}" # Other algorithms

    algo_order = sorted(algorithms, key=custom_algo_sort_key)


    # Header
    header = f"{'Function':<30}"
    for algo in algo_order:
        header += f" {algo:>14}"
    print(header)
    print("-" * 140)

    for func_name in functions:
        row = f"{func_name:<30}"
        func_data = summary[summary["function"] == func_name]
        best_val = func_data["mean_fitness"].min()

        for algo in algo_order:
            algo_data = func_data[func_data["algorithm"] == algo]
            if len(algo_data) > 0:
                val = algo_data["mean_fitness"].values[0]
                marker = " *" if val == best_val else "  "
                row += f" {val:>12.2e}{marker}"
            else:
                row += f" {'N/A':>14}"
        print(row)

    print("-" * 140)
    print("* = best algorithm for that function\n")

    # Gap vs CMA-ES
    print("Gap vs CMA-ES (algo_fitness - cmaes_fitness; positive = worse than CMA-ES):")
    print(f"{'Function':<30}", end="")
    non_cma = [a for a in algo_order if a != "CMA-ES"]
    for algo in non_cma:
        print(f" {algo:>14}", end="")
    print()
    print("-" * 140)

    for func_name in functions:
        func_data = summary[summary["function"] == func_name]
        cma_data = func_data[func_data["algorithm"] == "CMA-ES"]
        if len(cma_data) == 0:
            continue
        cma_val = cma_data["mean_fitness"].values[0]

        row = f"{func_name:<30}"
        for algo in non_cma:
            algo_data = func_data[func_data["algorithm"] == algo]
            if len(algo_data) > 0:
                gap = algo_data["mean_fitness"].values[0] - cma_val
                row += f" {gap:>+13.2e}"
            else:
                row += f" {'N/A':>14}"
        print(row)

    print()

    # Win counts
    print("Wins by algorithm (best mean fitness across functions):")
    win_counts = {}
    for func_name in functions:
        func_data = summary[summary["function"] == func_name]
        best_idx = func_data["mean_fitness"].idxmin()
        winner = func_data.loc[best_idx, "algorithm"]
        win_counts[winner] = win_counts.get(winner, 0) + 1
    for algo, wins in sorted(win_counts.items(), key=lambda x: -x[1]):
        print(f"  {algo:<20} {wins}/{len(functions)} wins")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run PSO/DE benchmark suite vs CMA-ES")
    parser.add_argument("--max-fe", type=int, default=100_000,
                        help="Max function evaluations per run (default: 100000)")
    parser.add_argument("--trials", type=int, default=3,
                        help="Independent trials (default: 3)")
    parser.add_argument("--output", type=str, default="history/benchmark_results",
                        help="Output directory (default: history/benchmark_results)")
    parser.add_argument("--jobs", type=int, default=4,
                        help="Parallel subprocess workers (default: 4)")
    parser.add_argument("--quick", action="store_true",
                        help="Quick run: 10k NFE, 1 trial")
    parser.add_argument("--no-incremental", action="store_true",
                        help="Force full re-run, ignoring existing results")
    parser.add_argument("--suite", type=str, default="standard",
                        choices=["standard", "hardmode", "p19", "rerun", "p20", "p20_5", "p21", "p22", "p24", "p25", "p26", "p28", "p29", "p30", "p31", "p32", "p33", "p34", "p35", "p36", "p38", "p41", "p44", "p46", "p47", "p48", "p49"],
                        help="Function suite: standard, hardmode, p19, rerun, p20, p20_5, p21, p22, p24 (Portfolio), or p25 (TopDE)")
    args = parser.parse_args()

    if args.quick:
        args.max_fe = 10_000
        args.trials = 1

    # Override globals based on suite selection
    if args.suite in ("hardmode", "p19"):
        from hardmode_functions import HARDMODE_FUNCTIONS, NDIM as HM_NDIM
        BENCHMARK_FUNCTIONS = HARDMODE_FUNCTIONS
        NDIM = HM_NDIM
        if args.suite == "p19":
            ALL_ALGORITHMS = P19_ALGORITHMS
            _SUITE_NAME = "p19"
            if args.output == "history/benchmark_results":
                args.output = "history/p19_results"
        else:
            ALL_ALGORITHMS = HARDMODE_ALGORITHMS
            _SUITE_NAME = "hardmode"
            if args.output == "history/benchmark_results":
                args.output = "history/hardmode_results"
    elif args.suite == "rerun":
        # Standard functions, focused algorithm list (post-epoch-bugfix rerun)
        ALL_ALGORITHMS = RERUN_ALGORITHMS
        _SUITE_NAME = "rerun"
        if args.output == "history/benchmark_results":
            args.output = "history/rerun_results"
    elif args.suite == "p20":
        # P20: Decoupled CMA/PSO population sizes
        ALL_ALGORITHMS = P20_ALGORITHMS
        _SUITE_NAME = "p20"
        if args.output == "history/benchmark_results":
            args.output = "history/p20_results"
    elif args.suite == "p20_5":
        # P20.5: Deep parameter sweep (higher budgets, larger pops, active CMA)
        ALL_ALGORITHMS = P20_5_ALGORITHMS
        _SUITE_NAME = "p20_5"
        if args.output == "history/benchmark_results":
            args.output = "history/p20_5_results"
    elif args.suite == "p21":
        # P21: BIPOP-Preconditioned PSO (restart strategy + PSO exploitation)
        ALL_ALGORITHMS = P21_ALGORITHMS
        _SUITE_NAME = "p21"
        if args.output == "history/benchmark_results":
            args.output = "history/p21_results"
    elif args.suite == "p22":
        # P22: Block-Diagonal / Subspace-Aware Whitening for Hybrid Functions
        from hardmode_functions import HARDMODE_FUNCTIONS, NDIM as HM_NDIM
        BENCHMARK_FUNCTIONS = HARDMODE_FUNCTIONS
        NDIM = HM_NDIM
        ALL_ALGORITHMS = P22_ALGORITHMS
        _SUITE_NAME = "p22"
        if args.output == "history/benchmark_results":
            args.output = "history/p22_results"
    elif args.suite == "p24":
        # P24: Pilot-Run Portfolio Selection (combined standard + hard-mode)
        from hardmode_functions import create_hardmode_functions
        hm_funcs = create_hardmode_functions(NDIM)
        BENCHMARK_FUNCTIONS = list(BENCHMARK_FUNCTIONS) + list(hm_funcs)
        ALL_ALGORITHMS = P24_ALGORITHMS
        _SUITE_NAME = "p24"
        if args.output == "history/benchmark_results":
            args.output = "history/p24_results"
    elif args.suite == "p25":
        # P25: TopDE Screening — 3 DE candidates on hard-mode suite
        from hardmode_functions import HARDMODE_FUNCTIONS, NDIM as HM_NDIM
        BENCHMARK_FUNCTIONS = HARDMODE_FUNCTIONS
        NDIM = HM_NDIM
        ALL_ALGORITHMS = P25_ALGORITHMS
        _SUITE_NAME = "p25"
        if args.output == "history/benchmark_results":
            args.output = "history/p25_results"
    elif args.suite == "p26":
        # P26: Portfolio-3 — combined standard + hard-mode suite (same as P24)
        from hardmode_functions import create_hardmode_functions
        hm_funcs = create_hardmode_functions(NDIM)
        BENCHMARK_FUNCTIONS = list(BENCHMARK_FUNCTIONS) + list(hm_funcs)
        ALL_ALGORITHMS = P26_ALGORITHMS
        _SUITE_NAME = "p26"
        if args.output == "history/benchmark_results":
            args.output = "history/p26_results"
    elif args.suite == "p28":
        # P28: Stagnation-switching Portfolio-3 — combined suite
        from hardmode_functions import create_hardmode_functions
        hm_funcs = create_hardmode_functions(NDIM)
        BENCHMARK_FUNCTIONS = list(BENCHMARK_FUNCTIONS) + list(hm_funcs)
        ALL_ALGORITHMS = P28_ALGORITHMS
        _SUITE_NAME = "p28"
        if args.output == "history/benchmark_results":
            args.output = "history/p28_results"
    elif args.suite == "p29":
        # P29: Adaptive pilot portfolio — combined suite
        from hardmode_functions import create_hardmode_functions
        hm_funcs = create_hardmode_functions(NDIM)
        BENCHMARK_FUNCTIONS = list(BENCHMARK_FUNCTIONS) + list(hm_funcs)
        ALL_ALGORITHMS = P29_ALGORITHMS
        _SUITE_NAME = "p29"
        if args.output == "history/benchmark_results":
            args.output = "history/p29_results"
    elif args.suite == "p30":
        # P30: Heterogeneous BIPOP — combined suite
        from hardmode_functions import create_hardmode_functions
        hm_funcs = create_hardmode_functions(NDIM)
        BENCHMARK_FUNCTIONS = list(BENCHMARK_FUNCTIONS) + list(hm_funcs)
        ALL_ALGORITHMS = P30_ALGORITHMS
        _SUITE_NAME = "p30"
        if args.output == "history/benchmark_results":
            args.output = "history/p30_results"
    elif args.suite == "p31":
        # P31: DDCMA + mLSHADE-RL sequential hybrid — combined suite
        from hardmode_functions import create_hardmode_functions
        hm_funcs = create_hardmode_functions(NDIM)
        BENCHMARK_FUNCTIONS = list(BENCHMARK_FUNCTIONS) + list(hm_funcs)
        ALL_ALGORITHMS = P31_ALGORITHMS
        _SUITE_NAME = "p31"
        if args.output == "history/benchmark_results":
            args.output = "history/p31_results"
    elif args.suite == "p32":
        # P32: 4-Arm Portfolio — combined suite
        from hardmode_functions import create_hardmode_functions
        hm_funcs = create_hardmode_functions(NDIM)
        BENCHMARK_FUNCTIONS = list(BENCHMARK_FUNCTIONS) + list(hm_funcs)
        ALL_ALGORITHMS = P32_ALGORITHMS
        _SUITE_NAME = "p32"
        if args.output == "history/benchmark_results":
            args.output = "history/p32_results"
    elif args.suite == "p33":
        # P33: Projected pilot portfolio — combined suite
        from hardmode_functions import create_hardmode_functions
        hm_funcs = create_hardmode_functions(NDIM)
        BENCHMARK_FUNCTIONS = list(BENCHMARK_FUNCTIONS) + list(hm_funcs)
        ALL_ALGORITHMS = P33_ALGORITHMS
        _SUITE_NAME = "p33"
        if args.output == "history/benchmark_results":
            args.output = "history/p33_results"
    elif args.suite == "p34":
        # P34: Online whitened mLSHADE-RL — combined suite
        from hardmode_functions import create_hardmode_functions
        hm_funcs = create_hardmode_functions(NDIM)
        BENCHMARK_FUNCTIONS = list(BENCHMARK_FUNCTIONS) + list(hm_funcs)
        ALL_ALGORITHMS = P34_ALGORITHMS
        _SUITE_NAME = "p34"
        if args.output == "history/benchmark_results":
            args.output = "history/p34_results"
    elif args.suite == "p35":
        # P35: Heavy-Tailed DDCMA — combined suite
        from hardmode_functions import create_hardmode_functions
        hm_funcs = create_hardmode_functions(NDIM)
        BENCHMARK_FUNCTIONS = list(BENCHMARK_FUNCTIONS) + list(hm_funcs)
        ALL_ALGORITHMS = P35_ALGORITHMS
        _SUITE_NAME = "p35"
        if args.output == "history/benchmark_results":
            args.output = "history/p35_results"
    elif args.suite == "p36":
        # P36: Sample-Reuse DDCMA — combined suite
        from hardmode_functions import create_hardmode_functions
        hm_funcs = create_hardmode_functions(NDIM)
        BENCHMARK_FUNCTIONS = list(BENCHMARK_FUNCTIONS) + list(hm_funcs)
        ALL_ALGORITHMS = P36_ALGORITHMS
        _SUITE_NAME = "p36"
        if args.output == "history/benchmark_results":
            args.output = "history/p36_results"
    elif args.suite == "p38":
        # P38: Cooperative Coevolution DDCMA — combined suite
        from hardmode_functions import create_hardmode_functions
        hm_funcs = create_hardmode_functions(NDIM)
        BENCHMARK_FUNCTIONS = list(BENCHMARK_FUNCTIONS) + list(hm_funcs)
        ALL_ALGORITHMS = P38_ALGORITHMS
        _SUITE_NAME = "p38"
        if args.output == "history/benchmark_results":
            args.output = "history/p38_results"
    elif args.suite == "p41":
        # P41+P42: Learning-curve portfolio selector — combined suite
        from hardmode_functions import create_hardmode_functions
        hm_funcs = create_hardmode_functions(NDIM)
        BENCHMARK_FUNCTIONS = list(BENCHMARK_FUNCTIONS) + list(hm_funcs)
        ALL_ALGORITHMS = P41_ALGORITHMS
        _SUITE_NAME = "p41"
        if args.output == "history/benchmark_results":
            args.output = "history/p41_results"

    elif args.suite == "p44":
        # P44: Cross-arm pilot inheritance
        from hardmode_functions import create_hardmode_functions
        hm_funcs = create_hardmode_functions(NDIM)
        BENCHMARK_FUNCTIONS = list(BENCHMARK_FUNCTIONS) + list(hm_funcs)
        ALL_ALGORITHMS = P44_ALGORITHMS
        _SUITE_NAME = "p44"
        if args.output == "history/benchmark_results":
            args.output = "history/p44_results"

    elif args.suite == "p46":
        # P46: Tabu-restart DDCMA
        from hardmode_functions import create_hardmode_functions
        hm_funcs = create_hardmode_functions(NDIM)
        BENCHMARK_FUNCTIONS = list(BENCHMARK_FUNCTIONS) + list(hm_funcs)
        ALL_ALGORITHMS = P46_ALGORITHMS
        _SUITE_NAME = "p46"
        if args.output == "history/benchmark_results":
            args.output = "history/p46_results"

    elif args.suite == "p47":
        # P47: BIPOP-DDCMA
        from hardmode_functions import create_hardmode_functions
        hm_funcs = create_hardmode_functions(NDIM)
        BENCHMARK_FUNCTIONS = list(BENCHMARK_FUNCTIONS) + list(hm_funcs)
        ALL_ALGORITHMS = P47_ALGORITHMS
        _SUITE_NAME = "p47"
        if args.output == "history/benchmark_results":
            args.output = "history/p47_results"

    elif args.suite == "p48":
        # P48: MMES + LMCMA as new ES arm candidates
        from hardmode_functions import create_hardmode_functions
        hm_funcs = create_hardmode_functions(NDIM)
        BENCHMARK_FUNCTIONS = list(BENCHMARK_FUNCTIONS) + list(hm_funcs)
        ALL_ALGORITHMS = P48_ALGORITHMS
        _SUITE_NAME = "p48"
        if args.output == "history/benchmark_results":
            args.output = "history/p48_results"

    elif args.suite == "p49":
        # P49: Hedged portfolio — split main budget between top-2 pilot arms
        from hardmode_functions import create_hardmode_functions
        hm_funcs = create_hardmode_functions(NDIM)
        BENCHMARK_FUNCTIONS = list(BENCHMARK_FUNCTIONS) + list(hm_funcs)
        ALL_ALGORITHMS = P49_ALGORITHMS
        _SUITE_NAME = "p49"
        if args.output == "history/benchmark_results":
            args.output = "history/p49_results"

    n_algorithms = len(ALL_ALGORITHMS) + 1  # +1 for CMA-ES
    total_runs = n_algorithms * len(BENCHMARK_FUNCTIONS) * args.trials

    suite_label = f" [{args.suite}]" if args.suite != "standard" else ""
    print(f"Benchmark config{suite_label}: {NDIM}D | {args.max_fe:,} max NFE | {args.trials} trials | {args.jobs} jobs")
    # Dynamically count algorithm types
    algo_counts = {}
    for algo_spec in ALL_ALGORITHMS:
        family = algo_spec["family"]
        algo_counts[family] = algo_counts.get(family, 0) + 1

    algo_str_parts = []
    for family, count in algo_counts.items():
        algo_str_parts.append(f"{count} {family}")

    print(f"Algorithms: CMA-ES + {' + '.join(algo_str_parts)} = {n_algorithms} total")
    print(f"Functions: {len(BENCHMARK_FUNCTIONS)}")
    print(f"Total possible runs: {total_runs}")
    if not args.no_incremental:
        print("Incremental mode: ON (use --no-incremental to force full re-run)")
    print()

    run_benchmark(args.max_fe, args.trials, args.output, n_jobs=args.jobs,
                  incremental=not args.no_incremental, suite=args.suite)
