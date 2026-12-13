PYTHON ?= python
RUNS ?= runs
ROOT ?= data/elliptic
DEVICE ?= cuda
MODELS ?= mlp gcn sage gat
FINAL_TEST ?= 0
FINAL_FLAG = $(if $(filter 1,$(FINAL_TEST)),--final-test,)
SHIFT_RUNS = $(if $(filter 1,$(FINAL_TEST)),final_runs,$(RUNS)_rolling_validation)

.PHONY: data check baselines sweep owned hybrid final shift plots reproduce demo

data:
	$(PYTHON) -m scripts.prepare_data --root $(ROOT)

check:
	$(PYTHON) -m scripts.check_interfaces
	$(PYTHON) -m scripts.check_training
	$(PYTHON) -m scripts.check_shift
	$(PYTHON) -m pytest tests -q

baselines:
	$(PYTHON) -m scripts.run_suite --suite baselines --root $(ROOT) --runs $(RUNS) --device cpu

sweep:
	$(PYTHON) -m scripts.run_suite --suite neural --models $(MODELS) --root $(ROOT) --runs $(RUNS) --device $(DEVICE)

owned:
	$(PYTHON) -m scripts.run_suite --suite neural --models mlp gcn --root $(ROOT) --runs $(RUNS) --device $(DEVICE)

hybrid:
	$(PYTHON) -m scripts.run_suite --suite hybrid --root $(ROOT) --runs $(RUNS)

final:
	$(PYTHON) -m scripts.finalize --runs $(RUNS) --output final_runs --device $(DEVICE) --root $(ROOT) --require-complete --final-test

shift:
	$(PYTHON) -m scripts.run_suite --suite rolling --models rf gcn --root $(ROOT) --runs $(SHIFT_RUNS) --device $(DEVICE) $(FINAL_FLAG)

plots:
	$(PYTHON) -m src.plots --runs $(RUNS) --output report/figures

# Reproduction defaults to validation only; final scoring is a separate reviewed step.
reproduce: check data
	$(PYTHON) -m scripts.complete_experiments --root $(ROOT) --runs outputs/reproduction-validation --output outputs/reproduction-final --plan outputs/reproduction-plan.json --device $(DEVICE)

demo:
	$(PYTHON) -m app.main --runs $(RUNS) --root $(ROOT)
