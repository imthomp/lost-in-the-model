#!/bin/bash
# ============================================================================
# Master dependency-chained submission for all publication extension jobs.
#
# Usage:
#   cd /home/it238/projects/lost-in-the-model
#   bash scripts/submit_all.sh
#
# Jobs already running (submitted in prior session):
#   11505847 — stats (mBERT + XLM-R, CPU)
#   11505848 — llama extract (GPU)
#   11505849 — patch llama (GPU, afterok:11505848)
#
# This script submits everything else with proper dependencies.
# Pass --dry-run to print commands without submitting.
# ============================================================================

set -euo pipefail
DRY_RUN=0
if [[ "${1:-}" == "--dry-run" ]]; then
    DRY_RUN=1
fi

submit() {
    local desc="$1"; shift
    if [[ $DRY_RUN -eq 1 ]]; then
        echo "[DRY-RUN] sbatch $*"
        echo "fake_${desc}_id"
    else
        local jid
        jid=$(sbatch "$@" | awk '{print $NF}')
        echo "$jid"
        echo "  Submitted $desc → job $jid" >&2
    fi
}

echo "========================================"
echo "Lost-in-the-Model: full pipeline submit"
echo "Date: $(date)"
echo "========================================"

# ── Tier 0: expand dataset (CPU, no deps) ────────────────────────────────────
EXPAND_JID=$(submit expand_dataset scripts/expand_dataset.sh)

# ── Tier 0: typology (CPU, uses existing d_en CSVs — no deps) ────────────────
submit typology scripts/typology.sh > /dev/null

# ── Tier 0: SAE (GPU, independent of embedding re-extraction) ────────────────
# NOTE: Requires Gemma-2-2B and Gemma-Scope cached on the login node first.
#       Run manually when confirmed:
#         sbatch scripts/sae.sh
echo "  (SAE job not submitted — cache Gemma-2-2B + Gemma-Scope first, then: sbatch scripts/sae.sh)" >&2

# ── Tier 1: re-extract mBERT + XLM-R after dataset expansion ─────────────────
EXTRACT_BOTH_JID=$(submit extract_both \
    --dependency=afterok:${EXPAND_JID} \
    scripts/extract_embeddings.sh --model both)

# ── Tier 2: all analyses that need updated mBERT/XLM-R embeddings ────────────
submit patch_both \
    --dependency=afterok:${EXTRACT_BOTH_JID} \
    scripts/patch.sh --model both > /dev/null

submit cross_lingual \
    --dependency=afterok:${EXTRACT_BOTH_JID} \
    scripts/cross_lingual.sh --model both > /dev/null

submit anchor_lang \
    --dependency=afterok:${EXTRACT_BOTH_JID} \
    scripts/anchor_lang.sh --model both > /dev/null

submit stats_new \
    --dependency=afterok:${EXTRACT_BOTH_JID} \
    scripts/stats.sh --model both > /dev/null

submit typology_new \
    --dependency=afterok:${EXTRACT_BOTH_JID} \
    scripts/typology.sh > /dev/null

echo ""
echo "All jobs submitted. Check queue with: squeue -u \$USER"
echo "========================================"
