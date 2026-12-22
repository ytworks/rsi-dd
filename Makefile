SHELL := /bin/bash
ENV_FILE := $(if $(wildcard .env),.env,.env.example)
COMPOSE := docker compose --env-file $(ENV_FILE) -f docker/compose.yaml
BUILD_ARGS := --build-arg UID=$(shell id -u) --build-arg GID=$(shell id -g)
# GPU の割り当て（.env の INFER_GPUS / TRAIN_GPU。scripts/runs/layout.sh）をこのレシピのシェルに読み込む。
# 以後のコマンドは RSI_REPLICA_URLS・RSI_TRAIN_GPU・INFER_GPU_<i> などを見る。
LAYOUT := L="$$(scripts/runs/layout.sh env)" && eval "$$L" &&
# 系譜・メタ試行など、全レプリカを動かしたまま学習するドライバ用（時分割の構成では止める）
LAYOUT_DEDICATED := L="$$(scripts/runs/layout.sh env --dedicated)" && eval "$$L" &&

.PHONY: build test test-serial fetch-model serve serve-one stop train-shell gpu-check logs layout health \
        shake generation lineage

build:            ## 開発用・学習用イメージをビルド
	$(COMPOSE) --profile dev --profile train build $(BUILD_ARGS)

# テストはファイル単位で並列に実行する（pytest-xdist --dist loadfile。tests/conftest.py を参照）。
# TEST_WORKERS で並列数、PYTEST_ARGS で追加の引数（ファイル、-k など）を渡せる。
TEST_WORKERS ?= 16
PYTEST_ARGS ?=

test:             ## GPU不要のテスト（並列）
	$(COMPOSE) --profile dev run --rm dev pytest -q -n $(TEST_WORKERS) --dist loadfile $(PYTEST_ARGS)

test-serial:      ## 同じテストを1プロセスで順に実行
	$(COMPOSE) --profile dev run --rm dev pytest -q $(PYTEST_ARGS)

fetch-model:      ## モデル重みを NVMe の HF キャッシュに取得
	$(COMPOSE) --profile dev run --rm dev hf download $${RSI_MODEL:-thinkingmachines/Inkling-2-Mini}

gpu-check:        ## ドライバとコンテナからのGPU可視性を確認
	bash scripts/gpu_check.sh

layout:           ## GPU の割り当て（推論レプリカ、学習）を表示
	scripts/runs/layout.sh show

serve-one:        ## INFER_GPUS の先頭の GPU に vLLM を1レプリカ起動（ポート 8000。Phase 0 用）
	$(LAYOUT) $(COMPOSE) --profile serve up -d vllm0

serve:            ## INFER_GPUS（と EVAL_GPUS）の各 GPU に vLLM を1つずつ起動（ポート 8000 から）
	$(LAYOUT) echo "replicas: $$RSI_INFER_SERVICES (GPUs $$RSI_SERVE_GPUS), evaluation only: $${RSI_EVAL_SERVICES:-none}" && \
	  $(COMPOSE) --profile serve up -d $$RSI_INFER_SERVICES $$RSI_EVAL_SERVICES

health:           ## 各レプリカの /health（評価専用のものも）
	$(LAYOUT) for u in $${RSI_REPLICA_URLS//,/ } $${RSI_EVAL_REPLICA_URLS//,/ }; do \
	  if curl -sf --max-time 5 "$${u%/v1}/health" > /dev/null; then echo "$$u ok"; else echo "$$u NOT READY"; fi; done

stop:
	$(COMPOSE) --profile serve --profile train --profile dev down

logs:
	$(COMPOSE) --profile serve logs -f --tail 100

train-shell:      ## 学習用コンテナに入る（TRAIN_GPU）
	$(LAYOUT) TRAIN_GPUS=$$RSI_TRAIN_GPU $(COMPOSE) --profile train run --rm train bash

# 世代を回す。GEN・RUN は必須ではない（既定 0・main）。ARGS は scripts/run_generation.sh の引数
# （例: ARGS="--until SELECT --set strategy.train.params.loss=opsd"、ARGS=--dry-run）。
GEN ?= 0
RUN ?= main
GENS ?=
NAME ?= shake1
ARGS ?=

shake:            ## 極小の世代0を最後まで（scripts/runs/shake.sh。run 名は NAME、既定 shake1）
	scripts/runs/shake.sh $(NAME) $(ARGS)

generation:       ## 1世代（scripts/runs/generation.sh：割り当てどおりの --urls / --train-gpu。時分割にも対応）
	scripts/runs/generation.sh --gen $(GEN) --run $(RUN) $(ARGS)

lineage:          ## 系譜（scripts/run_lineage.sh。GENS 必須。専用構成のみ）
	@test -n "$(GENS)" || { echo "make lineage needs GENS=N" >&2; exit 64; }
	$(LAYOUT_DEDICATED) scripts/run_lineage.sh --run $(RUN) --gens $(GENS) $(ARGS)

.PHONY: medchem-check medchem-prepare medchem-verify medchem-8gpu medchem-report medchem-progress medchem-control
medchem-progress:
	scripts/medchem.sh progress
.PHONY: medchem-archive medchem-hf-login medchem-hf-enable medchem-hf-check medchem-hf-sync
medchem-archive medchem-hf-login medchem-hf-enable medchem-hf-check medchem-hf-sync:
	scripts/medchem.sh $(patsubst medchem-%,%,$@)
medchem-check:
	scripts/medchem.sh check
medchem-prepare:
	scripts/medchem.sh prepare
medchem-verify:
	scripts/medchem.sh verify
.PHONY: medchem-verify-legacy
medchem-verify-legacy:
	scripts/medchem.sh legacy-verify
medchem-8gpu:
	scripts/medchem.sh main
medchem-report:
	scripts/medchem.sh report
medchem-control:
	scripts/medchem.sh control

.PHONY: medchem-rollback
medchem-rollback:
	@test "$(origin GEN)" != file || { echo "make medchem-rollback GEN=N" >&2; exit 64; }
	scripts/medchem.sh fork "$(GEN)"

.PHONY: medchem-stop medchem-resume medchem-final medchem-build medchem-assess
medchem-stop:
	scripts/medchem.sh stop
medchem-resume:
	scripts/medchem.sh resume
medchem-final:
	@test "$(origin GEN)" != file || { echo "make medchem-final GEN=N" >&2; exit 64; }
	scripts/medchem.sh final "$(GEN)"
medchem-build:
	scripts/medchem.sh build
medchem-assess:
	scripts/medchem.sh assess

.PHONY: medchem-dev-score
medchem-dev-score:
	scripts/medchem.sh dev-score

.PHONY: medchem-l2
medchem-l2:
	@test "$(origin GEN)" != file || { echo "make medchem-l2 GEN=N" >&2; exit 64; }
	scripts/medchem.sh l2 "$(GEN)"
