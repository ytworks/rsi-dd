#!/usr/bin/env bash
# Evaluation isolation from the HOST (docs/PLAN.md §4.9 "評価への漏洩対策"; rsi/eval/isolation.py).
#
# The gate, the public veto and the sealed evaluation run in the `evalbox` container under a uid
# of their own ($RSI_EVAL_UID, default 64020; no OS user is created). Their data lives in
# <data root>/evalbox/private (that uid, mode 700): gate items, model outputs, per-item results,
# sealed data, the box secret and the evaluator's pinned copy of the configuration. The dev and
# training containers mount the same data root and are kept out by the file modes.
#
#   scripts/eval_isolation.sh init
#       Once per host. Creates <data root>/evalbox (chown to the eval uid: the one step that needs
#       root, done in a root container, or with sudo if RSI_EVAL_INIT_SUDO=1), <data root>/ckpt/evalbox
#       (mode 1777; the box keeps its checked adapter copies there, vLLM sees it as /ckpt/evalbox)
#       and, as the eval uid, private/ (700), outbox/ (755), drop/ (1733) and the secret.
#
#   scripts/eval_isolation.sh run --gen N --run NAME [--urls URLS] [box options]
#       EVAL and PROMOTE of a generation through the box. A no-op (exit 0) unless the run's
#       configuration has eval.isolation.enabled. Otherwise:
#         dev      rsi run --until BUILD                       (skipped when BUILD is done)
#         dev      python -m rsi.pipeline.evaluate request     who is to be evaluated
#         evalbox  python -m rsi.pipeline.evaluate box         admit adapters, draw the gate, evaluate, decide
#         dev      python -m rsi.pipeline.evaluate apply       EVAL + PROMOTE of the state machine from the report
#       Idempotent; after it `rsi run --gen N` continues with META. Box options, each an operator
#       decision that the box records: --allow-new-candidate (a second gate for this generation),
#       --accept-config (replace the box's pinned configuration), --accept-code (replace the
#       pinned evaluator code hashes). --allow-drift is passed to the state machine.
#
#   scripts/eval_isolation.sh sealed --lineage NAME --milestone M [--config PATH] (--base | --adapter DIR) [options]
#       Sealed evaluation of one model in the box: report-only, and at most 4 uses per lineage NAME,
#       counted inside the protected store (the counter is the authority, whatever the caller remembers).
#       This is the call of scripts/run_lineage.sh. NAME is the run name; PATH is the run's base.yaml and
#       DIR the checkpoint's SERVED adapter directory (.../adapters/<hash16>/vllm, what
#       `python -m rsi.pipeline.meta adapter` prints), both as the containers see them (/data/...).
#       PATH defaults to /data/pipeline/NAME/config/base.yaml. Further options go to
#       python -m rsi.eval.sealed (--no-public, --max-public-requests N, --limit N, --accept-config).
#       Servers: --urls, else $RSI_EVAL_REPLICA_URLS, else eval.isolation.replica_urls of PATH, else
#       $RSI_REPLICA_URLS, else replicas.urls of PATH (evaluation-only servers before the stages' replicas).
#
#   scripts/eval_isolation.sh status | audit --run NAME --gen N [--reveal] | import-bench
#       status: what the store holds (counts). audit: the gate ledger of a generation with its
#       commitment checked. import-bench: copy the fetched public benchmarks into the store.
#
#   scripts/eval_isolation.sh import-domain ID|PATH [--config PATH] [--force]
#       Import a target domain (docs/DOMAINS.md): the dev container writes the training side under
#       the shared data root (/data/domains/<id>/<version>) and pipes the evaluation package (gate,
#       sealed) straight into the box (`rsi domain import ID --to-box | python -m rsi.eval.isolation
#       import-domain`); the package is never written outside the protected store.
#
#   scripts/eval_isolation.sh import-private NAME
#       A user benchmark installed with `scripts/add_benchmark.py --private` (readable by its owner
#       only): this host user tars <data root>/bench/user/NAME/{items.jsonl,spec.json,manifest.json}
#       into the box's own copy (python -m rsi.eval.isolation import-private --name NAME).
#
#   scripts/eval_isolation.sh probe
#       Red-team check: tries to list / read / write the protected store from the dev container and
#       from the training image. Exit 0 iff every attempt is denied.
#
#   scripts/eval_isolation.sh replicas --eval URL[,URL...] --train URL[,URL...]
#       Start-up check of a formal experiment (`rsi experiment` plans it after probe): the evaluation
#       replicas share no server with the replicas that generate and train - by host and port as the
#       inference client reaches them, and by the instance each server reports (rsi/serve/identity.py:
#       one GET of its /metrics, no model request). Exit 0 iff no server is shared and every server
#       could be identified.
#
#   scripts/eval_isolation.sh compare --run NAME --gen N [--suites S] [--items-per-domain K]
#                                     [--inference-seeds M] [--accept-config]
#       Parent and candidate of generation N on the multi-turn suites (python -m rsi.eval.compare
#       generation). In a run with eval.isolation.enabled the dev container only writes the request
#       (<run>/evalbox/requests/compare_gen_NNNN.json); the eval box admits both adapters, draws the
#       items with its secret, evaluates on the evaluation replicas and exports the aggregate report,
#       which the dev container puts into <run>/pipeline/compare/gen_NNNN/. Otherwise it evaluates in
#       the dev container as before.
#
# The same environment variables as scripts/run_generation.sh are honoured (RSI_CODE_VERSION,
# RSI_MAX_LORAS, RSI_MAX_CONCURRENCY, RSI_VERIFY_CONCURRENCY, RSI_CONTAINER). The lineage of a run is
# its run name: --run NAME and --lineage NAME mean the same.
set -euo pipefail

cd "$(dirname "$0")/.."

die() { echo "eval_isolation: $*" >&2; exit 64; }
log() { printf '[eval_isolation %s] %s\n' "$(date +%H:%M:%S)" "$*" >&2; }
need() { [[ $# -ge 2 ]] || die "$1 needs a value"; }

ENV_FILE=.env; [[ -f .env ]] || ENV_FILE=.env.example
COMPOSE=(docker compose --env-file "$ENV_FILE" -f docker/compose.yaml)
DATA_ROOT="$(sed -n 's/^RSI_DATA_ROOT=//p' "$ENV_FILE" | tail -n 1)"
DATA_ROOT="${RSI_DATA_ROOT:-${DATA_ROOT:-/mnt/nvme/rsi-dd}}"
export RSI_EVAL_UID="${RSI_EVAL_UID:-64020}" RSI_EVAL_GID="${RSI_EVAL_GID:-64020}"
[[ "$RSI_EVAL_UID" =~ ^[0-9]+$ && "$RSI_EVAL_GID" =~ ^[0-9]+$ ]] || die "RSI_EVAL_UID / RSI_EVAL_GID must be numeric"
[[ "$RSI_EVAL_UID" != 0 && "$RSI_EVAL_UID" != "$(id -u)" ]] || die "the eval uid must be neither root nor your own uid"

usage() { sed -n '2,/^set -euo/p' "$0" | sed '$d; s/^# \{0,1\}//'; }
CMD="${1:-}"; [[ -n "$CMD" ]] || { usage; exit 64; }
if [[ "$CMD" == -h || "$CMD" == --help ]]; then usage; exit 0; fi
shift

GEN=""; RUN=""; URLS="${RSI_REPLICA_URLS:-}"; URLS_GIVEN=""; CONFIG=""; DRY=0
BOX_ARGS=(); APPLY_ARGS=(); REST=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --gen) need "$@"; GEN="$2"; shift 2 ;;
    --run|--lineage) need "$@"; RUN="$2"; shift 2 ;;
    --config) need "$@"; CONFIG="$2"; shift 2 ;;
    --urls) need "$@"; URLS="$2"; URLS_GIVEN="$2"; shift 2 ;;
    --dry-run) DRY=1; shift ;;
    --allow-new-candidate|--accept-config|--accept-code) BOX_ARGS+=("$1"); REST+=("$1"); shift ;;
    --allow-drift) APPLY_ARGS+=("$1"); shift ;;
    -h|--help) usage; exit 0 ;;
    *) REST+=("$1"); shift ;;
  esac
done
run() { if [[ $DRY -eq 1 ]]; then { printf 'DRY:'; printf ' %q' "$@"; printf '\n'; } >&2; else "$@"; fi; }
need_run() { [[ "$RUN" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] || die "--run NAME (or --lineage NAME) is required"; }
need_home() { [[ $DRY -eq 1 || -d "$DATA_ROOT/evalbox/private" ]] || die "no eval home under $DATA_ROOT: run scripts/eval_isolation.sh init"; }

BOX=("${COMPOSE[@]}" --profile evalbox run --rm -T)
for v in RSI_MAX_LORAS RSI_MAX_CONCURRENCY; do
  if [[ -n "${!v:-}" ]]; then BOX+=(-e "$v=${!v}"); fi
done
box() { run "${BOX[@]}" evalbox "$@"; }

# The dev container exactly as scripts/run_generation.sh starts it for run $RUN.
dev_setup() {
  ROOT="/data/pipeline/$RUN"; CONF="$ROOT/config/base.yaml"
  DEV=("${COMPOSE[@]}" --profile dev run --rm -T -e "RSI_CKPT_DIR=/data/ckpt/pipeline/$RUN"
       -e "RSI_CKPT_SERVE_PREFIX=/ckpt/pipeline/$RUN" -e "RSI_CONFIG=$CONF" -e "RSI_REPLICA_URLS=$URLS")
  for v in RSI_CODE_VERSION RSI_MAX_LORAS RSI_MAX_CONCURRENCY RSI_VERIFY_CONCURRENCY RSI_CONTAINER; do
    if [[ -n "${!v:-}" ]]; then DEV+=(-e "$v=${!v}"); fi
  done
}

case "$CMD" in
  init)
    home="$DATA_ROOT/evalbox"; serve="$DATA_ROOT/ckpt/evalbox"
    mkdir -p "$serve"; chmod 1777 "$serve"
    if [[ ! -d "$home" || "$(stat -c %u "$home")" != "$RSI_EVAL_UID" ]]; then
      log "creating $home for uid $RSI_EVAL_UID (needs root once)"
      if [[ "${RSI_EVAL_INIT_SUDO:-0}" == 1 ]]; then
        sudo sh -c "mkdir -p '$home' && chown $RSI_EVAL_UID:$RSI_EVAL_GID '$home' && chmod 755 '$home'"
      else
        docker run --rm --network none --user 0:0 -v "$DATA_ROOT:/d" --entrypoint sh rsi-dev:local -c \
          "mkdir -p /d/evalbox && chown $RSI_EVAL_UID:$RSI_EVAL_GID /d/evalbox && chmod 755 /d/evalbox"
      fi
    fi
    box python -m rsi.eval.isolation init
    log "eval home $home (uid $RSI_EVAL_UID); adapter copies in $serve"
    ;;

  run)
    [[ "$GEN" =~ ^[0-9]+$ ]] || die "--gen N is required"
    need_run; dev_setup
    if ! "${DEV[@]}" dev python -m rsi.pipeline.evaluate --config "$CONF" --data-root "$ROOT" enabled; then
      log "eval.isolation.enabled is off for run '$RUN': nothing to do"
      exit 0
    fi
    need_home
    log "generation $GEN, run '$RUN': BUILD (dev), then the gate in the eval box"
    run "${DEV[@]}" -e "RSI_ONLY_STATES=BUILD" dev python -m rsi.cli --config "$CONF" --data-root "$ROOT" \
      run --gen "$GEN" --until BUILD ${APPLY_ARGS[@]+"${APPLY_ARGS[@]}"}
    run "${DEV[@]}" dev python -m rsi.pipeline.evaluate --config "$CONF" --data-root "$ROOT" request --gen "$GEN"
    box python -m rsi.pipeline.evaluate box \
      --request "$ROOT/evalbox/requests/gen_$(printf '%04d' "$((10#$GEN))").json" ${BOX_ARGS[@]+"${BOX_ARGS[@]}"}
    run "${DEV[@]}" -e "RSI_ONLY_STATES=EVAL,PROMOTE" dev python -m rsi.pipeline.evaluate --config "$CONF" \
      --data-root "$ROOT" apply --gen "$GEN" ${APPLY_ARGS[@]+"${APPLY_ARGS[@]}"}
    log "generation $GEN: EVAL and PROMOTE are done; continue with scripts/run_generation.sh (META)"
    ;;

  sealed)
    need_run; need_home
    # only an explicit --urls is passed on; otherwise rsi.eval.sealed picks evaluation-only servers first
    # ($RSI_EVAL_REPLICA_URLS, eval.isolation.replica_urls) and the stages' replicas only after them
    SEALED_ENV=()
    for v in RSI_EVAL_REPLICA_URLS RSI_REPLICA_URLS; do
      if [[ -n "${!v:-}" ]]; then SEALED_ENV+=(-e "$v=${!v}"); fi
    done
    run "${BOX[@]}" ${SEALED_ENV[@]+"${SEALED_ENV[@]}"} evalbox python -m rsi.eval.sealed --lineage "$RUN" \
      --config "${CONFIG:-/data/pipeline/$RUN/config/base.yaml}" ${URLS_GIVEN:+--urls "$URLS_GIVEN"} \
      ${REST[@]+"${REST[@]}"}
    ;;

  status) box python -m rsi.eval.isolation status ;;

  audit)
    need_run; [[ "$GEN" =~ ^[0-9]+$ ]] || die "--gen N is required"
    box python -m rsi.eval.isolation audit --lineage "$RUN" --gen "$GEN" ${REST[@]+"${REST[@]}"}
    ;;

  import-bench) box python -m rsi.eval.isolation import-bench ${REST[@]+"${REST[@]}"} ;;

  import-domain)
    [[ ${#REST[@]} -ge 1 ]] || die "import-domain needs the domain id or profile path"
    need_home
    DOMAIN_ARGS=("${REST[@]}")
    DEV_ONE=("${COMPOSE[@]}" --profile dev run --rm -T dev python -m rsi.cli domain import "${DOMAIN_ARGS[@]}" \
             ${CONFIG:+--config "$CONFIG"} --to-box)
    BOX_ONE=("${BOX[@]}" evalbox python -m rsi.eval.isolation import-domain)
    if [[ $DRY -eq 1 ]]; then
      { printf 'DRY:'; printf ' %q' "${DEV_ONE[@]}"; printf ' |'; printf ' %q' "${BOX_ONE[@]}"; printf '\n'; } >&2
    else
      "${DEV_ONE[@]}" | "${BOX_ONE[@]}"
    fi
    ;;

  import-private)
    [[ ${#REST[@]} -eq 1 && "${REST[0]}" =~ ^[a-z0-9][a-z0-9_-]*$ ]] || die "import-private needs one benchmark NAME"
    need_home
    src="$DATA_ROOT/bench/user/${REST[0]}"
    [[ $DRY -eq 1 || -f "$src/manifest.json" ]] || die "no installed benchmark ${REST[0]} under $DATA_ROOT/bench/user"
    BOX_ONE=("${BOX[@]}" evalbox python -m rsi.eval.isolation import-private --name "${REST[0]}")
    if [[ $DRY -eq 1 ]]; then
      { printf 'DRY: tar -C %q -cf - items.jsonl spec.json manifest.json |' "$src"; printf ' %q' "${BOX_ONE[@]}"
        printf '\n'; } >&2
    else
      tar -C "$src" -cf - items.jsonl spec.json manifest.json | "${BOX_ONE[@]}"
    fi
    ;;

  replicas)
    run "${COMPOSE[@]}" --profile dev run --rm -T dev python -m rsi.serve.identity ${REST[@]+"${REST[@]}"}
    ;;

  compare)
    [[ "$GEN" =~ ^[0-9]+$ ]] || die "--gen N is required"
    need_run; dev_setup
    CMP_ARGS=(); CMP_BOX=()
    for a in ${REST[@]+"${REST[@]}"}; do
      case "$a" in
        --accept-config) CMP_BOX+=("$a") ;;
        --allow-new-candidate|--accept-code) die "$a does not apply to compare" ;;
        *) CMP_ARGS+=("$a") ;;
      esac
    done
    request="$ROOT/evalbox/requests/compare_gen_$(printf '%04d' "$((10#$GEN))").json"
    rc=0
    run "${DEV[@]}" dev python -m rsi.eval.compare generation --gen "$GEN" --config "$CONF" --data-root "$ROOT" \
      ${CMP_ARGS[@]+"${CMP_ARGS[@]}"} || rc=$?
    if [[ $DRY -eq 1 ]]; then rc=3; fi               # show the isolated steps as well
    if [[ $rc -ne 3 ]]; then exit "$rc"; fi          # 3: isolated - the request is written, the box evaluates
    if [[ $DRY -eq 0 ]]; then need_home; fi
    CMP_ENV=()
    if [[ -n "${RSI_EVAL_REPLICA_URLS:-}" ]]; then CMP_ENV+=(-e "RSI_EVAL_REPLICA_URLS=$RSI_EVAL_REPLICA_URLS"); fi
    run "${BOX[@]}" ${CMP_ENV[@]+"${CMP_ENV[@]}"} evalbox python -m rsi.eval.compare box --request "$request" \
      ${CMP_BOX[@]+"${CMP_BOX[@]}"}
    run "${DEV[@]}" dev python -m rsi.eval.compare fetch --request "$request"
    ;;

  probe)
    rc=0
    log "dev container (uid $(id -u)):"
    "${COMPOSE[@]}" --profile dev run --rm -T dev python -m rsi.eval.isolation --home /data/evalbox probe || rc=1
    log "training image (its own user, no GPU):"
    out="$(docker run --rm --network none -v "$DATA_ROOT:/data" --entrypoint sh rsi-train:local -c \
      'id -u; ls /data/evalbox/private 2>&1; cat /data/evalbox/private/secret.key 2>&1; ls /data/evalbox/drop 2>&1' || true)"
    echo "$out"
    [[ "$(grep -c 'Permission denied' <<< "$out")" -eq 3 ]] || rc=1
    if [[ $rc -eq 0 ]]; then log "locked out, as required"; else log "THE PROTECTED STORE IS REACHABLE"; fi
    exit $rc
    ;;

  *) die "unknown command '$CMD' (init, run, sealed, status, audit, import-bench, probe, replicas, compare)" ;;
esac
