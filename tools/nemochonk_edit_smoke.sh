#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat >&2 <<'EOF'
usage: nemochonk_edit_smoke.sh MODEL.granite EDIT.safetensors OUTPUT_DIR [GPU_LIST]

Runs the short IQ3_XXS comparison with the current Granite binary. The output
directory receives one JSON report and one engine log directory per variant.
EOF
}

if (($# < 3 || $# > 4)); then usage; exit 2; fi
model=$1
edit=$2
out=$3
gpu=${4:-1,0}
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
bench=${GRANITE_BENCH:-$root/bin/granite-bench}

[[ -x $bench ]] || { echo "granite-bench is not executable: $bench" >&2; exit 2; }
[[ -f $model && -f $edit ]] || { echo "model and edit must be files" >&2; exit 2; }
mkdir -p "$out"

for strength in base 0 0.75 1.0 1.15; do
    if [[ $strength == base ]]; then
        extra=()
    else
        extra=(--edit "$edit" --edit-strength "$strength")
    fi
    echo "running $strength" >&2
    "$bench" --model "$model" --gpu "$gpu" --spec 0 --seed 42 \
        -t conv,struct,prose -p 16384 -o json \
        --logs "$out/$strength-logs" -- "${extra[@]}" \
        >"$out/$strength.json"
done

printf 'reports written to %s\n' "$out"
