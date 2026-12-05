COMPOSE := docker compose --env-file $(if $(wildcard .env),.env,.env.example) -f docker/compose.yaml
BUILD_ARGS := --build-arg UID=$(shell id -u) --build-arg GID=$(shell id -g)

.PHONY: build test test-serial fetch-model serve serve-one stop train-shell gpu-check logs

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

serve-one:        ## GPU0 に vLLM を1レプリカ起動（Phase 0 用）
	$(COMPOSE) --profile serve up -d vllm0

serve:            ## 4レプリカ起動（ポート 8000-8003、GPU 0-3）
	$(COMPOSE) --profile serve up -d vllm0 vllm1 vllm2 vllm3

stop:
	$(COMPOSE) --profile serve --profile train --profile dev down

logs:
	$(COMPOSE) --profile serve logs -f --tail 100

train-shell:      ## 学習用コンテナに入る
	$(COMPOSE) --profile train run --rm train bash
