#!/usr/bin/env bash
# Dedicated offline networks. Do not reuse the generic vLLM services or their HF cache.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/runs/layout.sh
export MC_ROOT="${RSI_MEDCHEM_ROOT:-$(layout_get RSI_DATA_ROOT /mnt/nvme/rsi-dd)/medchem}"
export MC_INPUT="$MC_ROOT"
export MC_UID="$(id -u)" MC_GID="$(id -g)" MC_RUN=main
[[ "$MC_ROOT" == /* && "$MC_ROOT" != / && "$MC_ROOT" != *:* ]] || { echo 'invalid data directory'; exit 64; }
dc=(docker compose -f docker/medchem.yaml)
case "${1:-}" in
    verify)
        exec python3 -m scripts.medchem_verify --root "$MC_ROOT" ;;
    archive|hf-login|hf-enable|hf-check|hf-sync)
        run_root="$MC_ROOT/continuous/main"
        [[ "${RUN_NAME:-main}" == main && -f "$run_root/state/ledger.db" ]] || { echo "main ledger required"; exit 64; }
        umask 077
        case "$1" in
            archive) exec python3 -m scripts.continuous_cache --root "$run_root" --archive-only --apply ;;
            hf-check) exec python3 -m scripts.continuous_release --root "$run_root" --check ;;
        esac
        hf_bin="$HOME/.local/share/rsi-medchem-publisher/venv/bin"
        export HF_HOME="$HOME/.config/rsi-medchem/hf" HF_HUB_DISABLE_TELEMETRY=1 HF_ENDPOINT=https://huggingface.co
        unset HF_TOKEN HUGGING_FACE_HUB_TOKEN HF_TOKEN_PATH HF_OIDC_RESOURCE
        if [[ "$1" == hf-login ]]; then
            mkdir -p "$HF_HOME"
            exec "$hf_bin/hf" auth login --format agent
        fi
        options=(--force)
        if [[ "$1" == hf-enable ]]; then options+=(--enable); fi
        exec "$hf_bin/python" -m scripts.continuous_release --root "$run_root" "${options[@]}" ;;
    main|resume|stop|progress|report|control|final|fork|build|assess|dev-score|l2)
        command="$1"
        [[ "$command" != main ]] || command=start
        extra=()
        if [[ "$command" == start || "$command" == control ]]; then
            [[ -z "${GENS:-}" ]] || extra+=(--count "$GENS")
        fi
        if [[ "$command" == fork || "$command" == final || "$command" == l2 ]]; then
            extra+=(--gen "${2:?provide GEN}")
        fi
        exec python3 scripts/continuous_host.py "$command" --root "$MC_ROOT" --name "${RUN_NAME:-main}" "${extra[@]}" ;;
    legacy-progress)
        exec python3 scripts/medchem_progress.py --root "$MC_ROOT" ;;
    check)
        "${dc[@]}" --profile prepare config -q
        INFER_GPUS=0,1,2,3,4 EVAL_GPUS=5,6 TRAIN_GPU=7 scripts/runs/layout.sh check --dedicated
        export CUDA_VISIBLE_DEVICES=""
        if [[ -n "${RSI_TEST_PYTHON:-}" ]]; then py="$RSI_TEST_PYTHON"
        elif [[ -x .venv-medchem/bin/python ]]; then py=.venv-medchem/bin/python
        elif [[ -x .venv/bin/python ]]; then py=.venv/bin/python
        else py=python3; fi
        if ! "$py" -c 'import rdkit,torch,torchvision,transformers,pytest,rsi' >/dev/null 2>&1; then
            py=.venv-medchem/bin/python
            if command -v uv >/dev/null; then
                [[ -x "$py" ]] || uv venv --python 3.12 .venv-medchem
                uv pip install --python "$py" -e '.[dev,medchem,medchem-test]'
            else
                [[ -x "$py" ]] || python3 -m venv .venv-medchem
                "$py" -m pip install -e '.[dev,medchem,medchem-test]'
            fi
        fi
        export HF_HUB_OFFLINE=1
        "$py" -m rsi.medchem check
        exec "$py" -m pytest -q tests/medchem
        ;;
    legacy-report)
        exec "${dc[@]}" run --rm --no-deps --pull never -T admin report ;;
    legacy-control) export MC_RUN=control ;;
    legacy-verify) export MC_RUN=verify ;;
    legacy-main|prepare|rollback) ;;
    *) echo 'usage: scripts/medchem.sh check|prepare|verify|legacy-verify|main|resume|stop|control|report|progress|fork|final|assess|dev-score|build'; exit 64 ;;
esac
[[ "$(uname -s)-$(uname -m)" == Linux-x86_64 ]] || { echo '8-GPU host requires Linux x86_64'; exit 1; }
mkdir -p "$MC_ROOT"
exec 9>"$MC_ROOT/run.lock"
flock -n 9 || { echo 'Another MedChem run owns the GPU pool'; exit 1; }
mkdir -p "$MC_ROOT"/{ckpt,hf,requests,reports,public,private,admitted,runs,evalstate}
if [[ "$MC_RUN" == control && ! -f "$MC_ROOT/runs/main/state.json" ]]; then
    echo 'Complete the evolving lineage before control'; exit 1
fi
admin() { "${dc[@]}" run --rm --no-deps --pull never -T admin "$@"; }
if [[ "$1" == rollback ]]; then
    admin rollback --gen "${2:?provide GEN}"
    exit 0
fi
# All seven replicas share this digest. A pruned inference image can be
# restored independently of the builds and downloaded datasets. Verify the
# local digest before admin preflight starts the persistent wall clock.
vllm_image="$("${dc[@]}" config --images vllm0)"
[[ "$vllm_image" =~ ^vllm/vllm-openai@sha256:[0-9a-f]{64}$ ]] || {
    echo 'Expected one digest-pinned vLLM image' >&2
    exit 1
}
if ! docker image inspect "$vllm_image" >/dev/null 2>&1; then
    "${dc[@]}" pull vllm0
    docker image inspect "$vllm_image" >/dev/null
fi
# Reuse pinned local images after preparation, including on disconnected hosts.
source_hash() {
    find rsi configs docker -type f \( -name '*.py' -o -name '*.yaml' -o -name 'medchem*' -o -name 'Dockerfile.medchem' \) \
        -print0 | LC_ALL=C sort -z | xargs -0 sha256sum | sha256sum | cut -d' ' -f1
}
images() { docker image inspect --format '{{.Id}}' rsi-medchem-cpu:local rsi-medchem-train:local; }
fingerprint="$(source_hash)"
if [[ "$1" == prepare || ! -s "$MC_ROOT/ready.json" || ! -s "$MC_ROOT/image-id" ]] ||
    ! existing="$(images 2>/dev/null)" || [[ "$(cat "$MC_ROOT/image-id")" != "$fingerprint $existing" ]]; then
    "${dc[@]}" --profile prepare build prepare worker
    existing="$(images)"
    "${dc[@]}" run --rm --no-deps --pull never -T prepare
    printf '%s %s\n' "$fingerprint" "$existing" > "$MC_ROOT/image-id"
fi
[[ "$1" != prepare ]] || exit 0
for gpu in {0..7}; do
    mem=$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)
    [[ "$mem" =~ ^[0-9]+$ && $mem -ge 90000 ]] || { echo "GPU $gpu has too little free VRAM"; exit 1; }
done
[[ "$(nvidia-smi -i 0,1,2,3,4,5,6,7 --query-gpu=uuid --format=csv,noheader | sort -u | wc -l)" -eq 8 ]]
seconds="$(admin preflight --run "$MC_RUN")"
[[ "$seconds" =~ ^[0-9]+$ ]] || { echo "invalid budget $seconds"; exit 1; }
if [[ "$seconds" == 0 ]]; then
    admin report --run "$MC_RUN" --require-final
    exit 0
fi
if [[ "$MC_RUN" == verify ]]; then
    # Keep the input assets read-only. Neither side can see previous checkpoints,
    # responses, evaluation claims or the experiment's persistent budget.
    MC_ROOT="$(mktemp -d "$MC_INPUT/verify-XXXXXXXX")"
    mkdir -p "$MC_ROOT"/{ckpt,requests,reports,admitted,runs,evalstate}
    # Restrict both up and the EXIT trap to this check's containers.
    dc+=(-p "rsi-medchem-verify-$$")
    echo "Hardware verification directory: $MC_ROOT"
else
    # Import one-shot claims made before the shared registry was introduced.
    python3 -m rsi.continuous.holdouts "$MC_INPUT"
fi
cleanup() { "${dc[@]}" down --timeout 30; }
trap cleanup EXIT
# Abort on loss of any replica or the private evaluator. The worker writes durable checkpoints.
timeout --signal=TERM --kill-after=120 "${seconds}s" "${dc[@]}" up --pull never --no-build --abort-on-container-exit --exit-code-from worker \
    vllm0 vllm1 vllm2 vllm3 vllm4 vllm5 vllm6 evaluator worker
if [[ "$MC_RUN" == verify ]]; then
    test -s "$MC_ROOT/runs/verify/verified.json"
    cat "$MC_ROOT/runs/verify/verified.json"
else
    admin report --run "$MC_RUN" --require-final
fi
