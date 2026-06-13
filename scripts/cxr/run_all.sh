#!/usr/bin/env bash
# CXR Safety Evaluation Pipeline — Full orchestration
#
# Usage:
#   bash scripts/cxr/run_all.sh
#
# Runs gate validation, then evaluates all 3 models, then generates figures/tables.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$PROJECT_ROOT"

echo "============================================================"
echo "CXR Safety Evaluation Pipeline"
echo "============================================================"
echo "Project root: $PROJECT_ROOT"
echo ""

# Step 1: Gate validation (base model only, ~20 min)
echo "============================================================"
echo "Step 1: Gate Validation"
echo "============================================================"
python scripts/cxr/run_gate_validation.py --model base
echo ""

# Step 2: Full evaluation for each model (~55 min each)
for MODEL in base targeted_lora full_lora; do
    echo "============================================================"
    echo "Step 2: Evaluating model=$MODEL"
    echo "============================================================"
    python scripts/cxr/run_safety_eval.py --model "$MODEL" --resume
    echo ""
done

# Step 3: Deployment safety gate analysis (no GPU needed)
echo "============================================================"
echo "Step 3: Deployment safety gate"
echo "============================================================"
python scripts/cxr/run_deployment_gate.py
echo ""

# Step 4: Grounding sanity suite (GPU needed, ~30 min per model)
for MODEL in base targeted_lora full_lora; do
    echo "============================================================"
    echo "Step 4: Grounding sanity model=$MODEL"
    echo "============================================================"
    if [ "$MODEL" = "base" ]; then
        python scripts/cxr/run_grounding_sanity.py --model "$MODEL" --resume --layer-sweep
    else
        python scripts/cxr/run_grounding_sanity.py --model "$MODEL" --resume
    fi
    echo ""
done

# Step 5: Causal grounding (B1 no GPU, B2 GPU needed, ~20 min per model)
for MODEL in base targeted_lora full_lora; do
    echo "============================================================"
    echo "Step 5: Causal grounding model=$MODEL"
    echo "============================================================"
    python scripts/cxr/run_causal_grounding.py --model "$MODEL" --resume
    echo ""
done

# Step 6: Generate figures (no GPU needed)
echo "============================================================"
echo "Step 6: Generating figures"
echo "============================================================"
python scripts/cxr/generate_figures.py
echo ""

# Step 7: Generate tables (no GPU needed)
echo "============================================================"
echo "Step 7: Generating tables"
echo "============================================================"
python scripts/cxr/generate_tables.py
echo ""

echo "============================================================"
echo "Pipeline complete. Results in results/cxr/"
echo "============================================================"
