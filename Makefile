PYTHON ?= python3
DATASET ?= mixomics_nutrimouse
OMP_NUM_THREADS ?= 1
OPENBLAS_NUM_THREADS ?= 1
MKL_NUM_THREADS ?= 1
NUMEXPR_NUM_THREADS ?= 1
VECLIB_MAXIMUM_THREADS ?= 1

export OMP_NUM_THREADS
export OPENBLAS_NUM_THREADS
export MKL_NUM_THREADS
export NUMEXPR_NUM_THREADS
export VECLIB_MAXIMUM_THREADS

.PHONY: data figures scaling

data:
	$(PYTHON) empirical/real_data_experiment.py --dataset $(DATASET) --prepare-only

figures:
	$(PYTHON) plotting_scripts/generate_all_figures.py

scaling:
	$(PYTHON) plotting_scripts/plot_scaling.py
