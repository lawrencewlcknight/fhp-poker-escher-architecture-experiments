#!/usr/bin/env bash
set -Eeuo pipefail
ACTION="${1:-run}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_DIR"
if [[ "$ACTION" == smoke-local ]]; then
  exec "${PYTHON:-python3}" -m experiments.fhp.exp44_fhp_grouped_policy_ablation.run smoke-local \
    --output-root "${EXP44_OUTPUT:-$(mktemp -d /tmp/exp44-smoke.XXXXXX)}" \
    --rare-panel "${EXP44_RARE_PANEL:-cloud_outputs/exp37-critic-compare-20261019-222256/analysis/rare_panel.json}" \
    --evaluation-workers 1
fi
: "${PROJECT_ID:?Set PROJECT_ID}"
: "${REGION:?Set REGION}"
: "${BUCKET:?Set BUCKET}"
: "${SA_EMAIL:?Set SA_EMAIL}"
: "${REPO_REF:?Set REPO_REF to the pushed commit containing Experiment 44}"
REPO_REF="$(git rev-parse "$REPO_REF^{commit}")"
RUN_ID="${RUN_ID:-exp44-grouping-$(date -u '+%Y%m%d-%H%M%S')}"
EXP44_PARALLELISM="${EXP44_PARALLELISM:-3}"
[[ "$BUCKET" == gs://* ]] && BUCKET_ROOT="${BUCKET%/}" || BUCKET_ROOT="gs://${BUCKET%/}"
ARGS=(--run-id "$RUN_ID" --bucket-root "$BUCKET_ROOT" --service-account "$SA_EMAIL"
      --repo-ref "$REPO_REF" --project-id "$PROJECT_ID" --region "$REGION" --parallelism "$EXP44_PARALLELISM")
JOB_DIR="${EXP44_RUN_DIR:-$REPO_DIR/outputs/batch/$RUN_ID}"
mkdir -p "$JOB_DIR"
BUILDER="$SCRIPT_DIR/exp44_grouped_policy_batch.py"
if [[ "$ACTION" != dry-run ]]; then
  SNAPSHOT="$(mktemp -d /tmp/exp44-launch.XXXXXX)"
  # Build submitted scripts from the same revision the VM will execute. No
  # shared/partial-clone worktree and no dependency on uncommitted local code.
  git archive "$REPO_REF" gcp/exp44_grouped_policy_batch.py gcp/exp1_grouped_wide_batch.py \
    experiments/__init__.py experiments/fhp/__init__.py \
    experiments/fhp/exp38_fhp_strength_critic2500_48h/__init__.py \
    experiments/fhp/exp38_fhp_strength_critic2500_48h/contract.py \
    experiments/fhp/exp44_fhp_grouped_policy_ablation | tar -x -C "$SNAPSHOT"
  BUILDER="$SNAPSHOT/gcp/exp44_grouped_policy_batch.py"
fi
case "$ACTION" in
  dry-run)
    for kind in smoke train aggregate controller; do
      python3 "$BUILDER" build "${ARGS[@]}" --kind "$kind" --output "$JOB_DIR/$kind.json"
    done
    echo "Working-tree specifications only: $JOB_DIR. No cloud job submitted." ;;
  preflight|run|resume|smoke-cloud)
    python3 "$BUILDER" preflight "${ARGS[@]}" --output "$JOB_DIR/source_receipt.json"
    if [[ "$ACTION" == smoke-cloud ]]; then
      python3 "$BUILDER" submit "${ARGS[@]}" --kind smoke
    elif [[ "$ACTION" == run ]]; then
      python3 "$BUILDER" submit "${ARGS[@]}" --kind controller
    elif [[ "$ACTION" == resume ]]; then
      python3 "$BUILDER" submit "${ARGS[@]}" --kind controller --resume
    fi
    echo "Results: $BUCKET_ROOT/$RUN_ID/analysis/" ;;
  status) python3 "$BUILDER" status "${ARGS[@]}" ;;
  *) echo "Usage: $0 [smoke-local|dry-run|preflight|smoke-cloud|run|resume|status]" >&2; exit 2 ;;
esac
