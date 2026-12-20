PYTHON ?= python3
MLX_PYTHON ?= .venv-mlx/bin/python
export TOKENIZERS_PARALLELISM = false
export OMP_NUM_THREADS = 4

.PHONY: help demo test smoke lint audit cpu predict-cpu benchmark-cpu baseline \
        train preflight encoder cascade qwen benchmark-qwen ensemble check score errors experiments refine

help:
	@echo "make demo           Show candidate and context rules (standard library)"
	@echo "make test           Run unit tests without data or weights"
	@echo "make smoke          Train and rescore a small, synthetic CPU dataset"
	@echo "make audit          Check overlaps, annotation and coverage"
	@echo "make cpu            Fit CatBoost and export test and validation CSVs"
	@echo "make predict-cpu    Predict from saved trees and test.csv"
	@echo "make baseline       Fit CatBoost and RuBERT-tiny2"
	@echo "make train          Fit the full ensemble (Apple Silicon, MPS and MLX)"
	@echo "make ensemble       Rebuild from saved component scores"
	@echo "make refine         Recheck offers and save an alternative CSV"
	@echo "make score          Score the final validation CSV"
	@echo "make experiments    Recompute validation tables"
	@echo "make errors         Compare the final model with the unmodified ensemble"

demo:
	$(PYTHON) -S src/demo.py

test:
	PYTHONPATH=src $(PYTHON) -m unittest discover -s tests -v

smoke:
	$(PYTHON) tests/smoke_cpu.py

lint:
	ruff check --select E4,E7,E9,F,I src tests
	ruff format --check src tests

audit:
	$(PYTHON) src/audit.py

cpu:
	$(PYTHON) -u src/cpu.py
	$(PYTHON) src/score.py val.csv outputs/cpu/validation.csv

predict-cpu:
	$(PYTHON) src/cpu.py --predict

benchmark-cpu:
	$(PYTHON) src/cpu.py --predict --repeats 3

baseline:
	$(PYTHON) src/run.py train

preflight:
	@for file in train.csv val.csv test.csv; do \
		test -s "$$file" || { echo "Missing input: $$file"; exit 1; }; \
	done
	@$(PYTHON) -c 'import sys, torch; torch.backends.mps.is_available() or sys.exit("Full training needs MPS. Use make cpu or make baseline instead.")'
	@$(MLX_PYTHON) -c 'import mlx.core, mlx_lm' || { echo "Install the separate MLX environment as described in docs/run.md"; exit 1; }
	@echo "MPS and MLX available"

train: preflight
	$(MAKE) baseline
	$(MAKE) encoder
	$(MAKE) cascade
	$(MAKE) qwen
	$(MAKE) ensemble

encoder:
	$(PYTHON) src/prepare_encoder.py
	set -e; for k in 0 1 2 3 4; do \
		budget=1024; if [ $$k -lt 2 ]; then budget=2048; fi; \
		$(PYTHON) -u src/train_encoder.py --folds $$k --budget $$budget; \
	done

cascade:
	$(PYTHON) src/cascade.py

qwen:
	$(PYTHON) src/budget_check.py
	$(PYTHON) src/common.py
	$(PYTHON) -c 'from huggingface_hub import snapshot_download; snapshot_download("mlx-community/Qwen2.5-7B-Instruct-4bit", revision="c26a38f6a37d0a51b4e9a1eb3026530fa35d9fed", local_dir="qwen")'
	$(PYTHON) src/prepare_q.py
	$(MLX_PYTHON) -u src/qfit.py

benchmark-qwen:
	$(MLX_PYTHON) -u src/qfit.py --benchmark 40

ensemble:
	$(PYTHON) src/ensemble.py
	$(MAKE) check

check:
	@set -e; for tag in joint services context offers; do \
		echo "Checking outputs/$$tag/answer.csv"; \
		$(PYTHON) src/validate.py "outputs/$$tag/answer.csv"; \
	done

score:
	$(PYTHON) src/score.py val.csv outputs/offers/validation.csv

errors:
	$(PYTHON) src/errors.py

experiments:
	$(PYTHON) src/experiments.py

refine:
	$(PYTHON) src/refine.py
	$(PYTHON) src/score.py val.csv outputs/refined/validation.csv
