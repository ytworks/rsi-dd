#!/usr/bin/env bash
# Live smoke test of PROPOSE..SELECT against running servers (NOT part of `make test`).
# Uses scripts/run_generation.sh with tiny sizes and prints a summary of what happened.
#
#   scripts/smoke_pipeline.sh                          # http://localhost:8021/v1, a fresh run name
#   SMOKE_URL=http://localhost:8001/v1,http://localhost:8002/v1 SMOKE_RUN=mysmoke N_PROPOSALS=8 \
#     N_ATTEMPTS=4 scripts/smoke_pipeline.sh
#
# The servers (comma-separated OpenAI base URLs) must serve the base model. Data goes to
# $RSI_DATA_ROOT/pipeline/<run>; running the script again with the same SMOKE_RUN resumes that
# run (finished requests are not repeated).
#
# Optional second half, BUILD..META for real but WITHOUT training:
#   SMOKE_ADAPTER=/data/ckpt/phase0_attn/adapter   (a PEFT adapter directory as the dev container sees it)
# The TRAIN stage is replaced by a stub that copies this adapter; BUILD then converts it and
# loads it into the replicas (they need run-time LoRA loading, see scripts/run_generation.sh),
# EVAL runs a tiny gate (GATE_ITEMS per domain, one seed) and PROMOTE decides. The adapter is
# unloaded from the replicas at the end.
set -euo pipefail

cd "$(dirname "$0")/.."

URL="${SMOKE_URL:-http://localhost:8021/v1}"
RUN="${SMOKE_RUN:-smoke-$(date +%Y%m%d-%H%M%S)}"
N_PROPOSALS="${N_PROPOSALS:-6}"
N_ATTEMPTS="${N_ATTEMPTS:-4}"
MAX_TOKENS="${MAX_TOKENS:-4000}"
GATE_ITEMS="${GATE_ITEMS:-1}"
DIFFICULTY="${DIFFICULTY:-0.5}"   # difficulty knob of the proposal prompt, 0..1
ADAPTER="${SMOKE_ADAPTER:-}"
# The state machine refuses to continue a generation when the repository's commit changed. A smoke
# run is about plumbing, so its code version is a fixed label unless RSI_CODE_VERSION is given.
export RSI_CODE_VERSION="${RSI_CODE_VERSION:-smoke}"

curl -sf "${URL%%,*}/models" > /dev/null || { echo "smoke_pipeline: no server at ${URL%%,*}" >&2; exit 1; }

ENV_FILE=.env; [[ -f .env ]] || ENV_FILE=.env.example
ROOT="/data/pipeline/$RUN"
DEV=(docker compose --env-file "$ENV_FILE" -f docker/compose.yaml --profile dev run --rm -T
     -e "RSI_CODE_VERSION=$RSI_CODE_VERSION" -e "RSI_REPLICA_URLS=$URL" -e "RSI_CKPT_DIR=/data/ckpt/pipeline/$RUN"
     -e "RSI_CKPT_SERVE_PREFIX=/ckpt/pipeline/$RUN")

t0=$SECONDS
status=0
scripts/run_generation.sh --gen 0 --run "$RUN" --until SELECT --urls "$URL" \
  --n-proposals "$N_PROPOSALS" --n-attempts "$N_ATTEMPTS" --min-experiences 1 \
  --max-tokens "$MAX_TOKENS" --b-max-tokens $((4 * MAX_TOKENS)) \
  --gate-items "$GATE_ITEMS" --set gate.seeds_per_item=1 \
  --set "strategy.curriculum.difficulty=$DIFFICULTY" \
  --set "strategy.curriculum.params={max_tokens: $MAX_TOKENS}" \
  --set "strategy.teacher.params={k_schedule: [4], max_revisions: 1, max_tokens: $MAX_TOKENS}" || status=$?
echo "smoke_pipeline: PROPOSE..SELECT took $((SECONDS - t0))s, exit status $status" >&2

if [[ $status -eq 0 && -n "$ADAPTER" ]]; then
  t1=$SECONDS
  "${DEV[@]}" -e "SMOKE_ROOT=$ROOT" -e "SMOKE_ADAPTER=$ADAPTER" dev python - <<'PY' || status=$?
import os, sys

from rsi.orchestrator.config import load_config
from rsi.orchestrator.state_machine import OK_STATUSES, GenerationRunner
from rsi.pipeline import build_stages
from rsi.pipeline.build import _runtime
from rsi.pipeline.testing import ExistingAdapterTrainer

root = os.environ["SMOKE_ROOT"]
conf = f"{root}/config/base.yaml"
rt = _runtime(conf, root)
rt.train_fn = ExistingAdapterTrainer(os.environ["SMOKE_ADAPTER"])  # TRAIN is a stub here
config, strategy = load_config(conf, root)
runner = GenerationRunner(config=config, strategy=strategy, stages=build_stages(rt), registry=rt.registry,
                          artifacts=rt.artifacts)
res = runner.run(0)
print(f"generation 0: {res.status.value}\n  {res.detail}\n  candidate {res.candidate_ckpt}", file=sys.stderr)
rt.ensure_served([res.parent_ckpt])  # leave the replicas as we found them: unload the smoke adapter
sys.exit(0 if res.status in OK_STATUSES else 2)
PY
  echo "smoke_pipeline: TRAIN(stub)..META took $((SECONDS - t1))s, exit status $status" >&2
fi

"${DEV[@]}" dev python -m rsi.pipeline.report --config "$ROOT/config/base.yaml" --data-root "$ROOT" --gen 0
echo "smoke_pipeline: run '$RUN', exit status $status, wall time $((SECONDS - t0))s" >&2
exit "$status"
