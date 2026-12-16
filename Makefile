.PHONY: kaggle-push kaggle-status kaggle-pull setup test train train-smoke runs evaluate push \
	hf-login watch jobs jobs-watch modal-evaluate modal-score modal-demo \
	slides demo

setup:
	uv python install
	uv sync --locked
	uv run --locked --no-sync pre-commit install

test:
	uv run --locked pytest

# ---- Modal, from a development machine after uv run modal setup (docs/MODAL.md) ----

# Summarize the test split of a release with a Hugging Face LoRA adapter served by vLLM on L40S
# GPUs and download the run to outputs/modal/. The same line again resumes an interrupted run.
#   make modal-evaluate RELEASE_DIR=<dir> ADAPTER=<owner>/<repo> SUBFOLDER=checkpoint-448 LIMIT=4
# Optional: SUBFOLDER, REVISION, GPUS (default 4), WORKERS (per GPU, default 16), LIMIT, NAME.
modal-evaluate:
	uv run --locked modal run scripts/modal/inference.py --release-dir $(RELEASE_DIR) \
		--adapter-repo $(ADAPTER) $(if $(SUBFOLDER),--adapter-subfolder $(SUBFOLDER)) \
		$(if $(REVISION),--adapter-revision $(REVISION)) $(if $(GPUS),--gpus $(GPUS)) \
		$(if $(WORKERS),--workers $(WORKERS)) $(if $(LIMIT),--limit $(LIMIT)) \
		$(if $(NAME),--run-name $(NAME))

# Score a prediction run on one L40S like make evaluate and the Kaggle faithfulness job:
# ROUGE, chrF++, BERTScore and faithfulness into PREDICTIONS/evaluation and /faithfulness.
#   make modal-score RELEASE_DIR=<dir> PREDICTIONS=<run dir> TRAINING_RELEASE=chapter-summary-v1
# Optional: TRAINING_RELEASE for a trained model without run.json, OVERWRITE=1.
modal-score:
	uv run --locked modal run scripts/modal/evaluation.py --release-dir $(RELEASE_DIR) \
		--predictions-dir $(PREDICTIONS) \
		$(if $(TRAINING_RELEASE),--training-release $(TRAINING_RELEASE)) \
		$(if $(OVERWRITE),--overwrite)

# Serve the built results demo (.artifacts/demo-site) from a small Modal CPU container, behind a
# login page with one shared password. Prints the URL and runs until Ctrl-C, which takes it down.
# The Try it page starts one L40S container with vLLM, which stops 5 minutes after the last text.
modal-demo:
	uv run --locked modal serve scripts/modal/demo.py

# ---- Laptop: final presentation (slides/README.md), inputs copied into .artifacts first ----

# Charts and numbers for the slides into slides/figures/.
slides:
	uv run --locked --group slides python slides/figures.py

# Build the local results demo into .artifacts/demo-site and serve it on http://127.0.0.1:8000.
# It shows copyrighted texts: keep it on this machine.
demo:
	uv run --locked --group slides python slides/demo/build.py
	uv run --locked python -m http.server 8000 --bind 127.0.0.1 --directory .artifacts/demo-site

# ---- Laptop: faithfulness on a free Kaggle GPU, see scripts/kaggle/faithfulness.sh ----

# Upload runs from ~/ukrscisumm-local/runs (all by default) and start the private kernel.
#   make kaggle-push RUNS="test-chapter-summary-v1-base test-lora-chapter-summary-v1-1024steps"
#   make kaggle-status                     # queued, running, complete or error
#   make kaggle-pull                       # results and comparison with the base run
kaggle-push:
	@bash scripts/kaggle/faithfulness.sh push $(RUNS)

kaggle-status:
	@bash scripts/kaggle/faithfulness.sh status

kaggle-pull:
	@bash scripts/kaggle/faithfulness.sh pull

# ---- JUPITER login node, after: source scripts/jupiter/login.sh <project> ----

# Fine-tune on one node with four GPUs; the same line again resumes an interrupted run.
#   make train-smoke METHOD=full            # first: 4 steps on the longest examples
#   make train METHOD=full STEPS=400        # STEPS defaults to max_steps of the config
#   make train METHOD=full AFTER=<job id>   # start only if that job (the smoke test) succeeded
#   make train METHOD=full DRY_RUN=1        # only check the inputs, submit nothing
# METHOD is full or lora. Optional: TIME=12:00:00, RELEASE, NAME, ACCOUNT.
train train-smoke:
	@STEPS=$(STEPS) TIME=$(TIME) RELEASE=$(RELEASE) NAME=$(NAME) ACCOUNT=$(ACCOUNT) \
		AFTER=$(AFTER) DRY_RUN=$(DRY_RUN) bash scripts/jupiter/train.sh $(if $(filter train,$@),run,smoke) $(METHOD)

# Table of your training runs: status, steps, examples seen, losses, peak memory, hours.
runs:
	@bash -c 'source scripts/jupiter/environment.sh && \
		uv run --locked --offline --no-sync ukrscisumm training-runs "$$UKRSCISUMM_RUNS"'

# Summarize the test split with a model, then score it: two jobs. Works while the model is
# still training (the jobs wait for it), and the same line again continues where it stopped.
#   make evaluate RUN=base                                # the original model
#   make evaluate RUN=full-chapter-summary-v1-512steps    # a run from make runs or make jobs
#   make evaluate RUN=lora-chapter-summary-v1-1024steps CHECKPOINT=512
# Optional: BEGIN=now (do not wait for the training job), TIME=08:00:00, DRY_RUN=1, RELEASE,
# METHOD, ACCOUNT.
evaluate:
	@CHECKPOINT=$(CHECKPOINT) BEGIN=$(BEGIN) TIME=$(TIME) RELEASE=$(RELEASE) METHOD=$(METHOD) \
		ACCOUNT=$(ACCOUNT) DRY_RUN=$(DRY_RUN) bash scripts/jupiter/evaluate.sh $(RUN)

# Upload a run's final model, and LoRA checkpoints by step, to a private Hugging Face repository.
#   make hf-login                                                       # once
#   make push RUN=lora-chapter-summary-v1-1024steps REPO=<user>/<name> CHECKPOINTS=512
push:
	@CHECKPOINTS="$(CHECKPOINTS)" DRY_RUN=$(DRY_RUN) bash scripts/jupiter/push.sh $(RUN) $(REPO)

hf-login:
	@bash -c 'source scripts/jupiter/environment.sh && \
		uv run --locked --offline --no-sync hf auth login'

# Follow a job's log live, your newest job unless JOB=<job id>. Ctrl-C stops only the watching.
watch:
	@bash scripts/jupiter/watch.sh $(JOB)

# Your jobs since today (SINCE=YYYY-MM-DD[THH:MM]; ACTIVE=1 hides finished ones), with
# the estimated start of pending jobs and the last log line of running ones.
jobs:
	@ACTIVE=$(ACTIVE) bash scripts/jupiter/jobs.sh $(SINCE)

# make jobs redrawn every EVERY seconds (default 60, please not below 30); Ctrl-C stops it.
jobs-watch:
	@if command -v watch >/dev/null; then \
		watch -t -n $(or $(EVERY),60) "date '+%F %T'; ACTIVE=$(ACTIVE) bash scripts/jupiter/jobs.sh $(SINCE)"; \
	else \
		while true; do clear; date '+%F %T'; ACTIVE=$(ACTIVE) bash scripts/jupiter/jobs.sh $(SINCE); sleep $(or $(EVERY),60); done; \
	fi
