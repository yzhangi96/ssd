# Shared and Specific Decomposition (SSD)

Experiment code and archived result tables for the manuscript's real-data
comparisons, Type 1 error and power studies, and runtime scaling benchmark.

Use Python 3.12 and install the dependencies:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Recreate all four manuscript figures from the archived tables in `results/`:

```bash
make figures PYTHON=python
```

Run the paper experiments from the repository root:

```bash
python empirical/real_data_experiment.py --dataset mixomics_nutrimouse --trials 200 --jobs 5 --concurrent-models
python simulation/simulation_experiment.py --trials 1000 --jobs 4
python power/power_experiment.py
python scaling/scaling_experiment.py --dimension all --trials 50
```


```text
methods/           functions for SSD and comparison methods
data_prep/         dataset download and preprocessing
empirical/         runs real-data experiment from paper
simulation/        Type 1 error experiment 
power/             power experiments
scaling/           runtime benchmarks
plotting_scripts/  manuscript figures plotting
results/           saved results for plotting
```
