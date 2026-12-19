PYTHON ?= python3
MLX_PYTHON ?= .venv-mlx/bin/python
export TOKENIZERS_PARALLELISM = false
export OMP_NUM_THREADS = 4

.PHONY: test train baseline encoder cascade qwen ensemble check

test:
	PYTHONPATH=src $(PYTHON) -m unittest discover -s tests -v

train:
	$(MAKE) baseline
	$(MAKE) encoder
	$(MAKE) cascade
	$(MAKE) qwen
	$(MAKE) ensemble

baseline:
	$(PYTHON) src/run.py train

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
	$(PYTHON) src/reverse.py
	$(MLX_PYTHON) -u src/qfit.py

ensemble:
	test -s outputs/qscore.json && test -s outputs/cascade/scores.npz
	$(PYTHON) src/ensemble.py
	$(MAKE) check

check:
	set -e; for tag in joint services context offers; do \
		PYTHONPATH=src $(PYTHON) -c 'from validate import check; import sys; print(sys.argv[1], check(sys.argv[1]))' "outputs/$$tag/answer.csv"; \
	done
