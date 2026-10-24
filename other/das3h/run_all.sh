#!/usr/bin/env bash

set -euo pipefail

DATA_DIR="data/assistments12"

run_model() {
    local name="$1"
    local suffix="$2"
    shift 2

    # Zachowaj parametry modelu
    local -a params=("$@")
    local data_file="${DATA_DIR}/X-${suffix}.npz"

    echo
    echo "========================================"
    echo "Model: ${name}"
    echo "Plik:  ${data_file}"
    echo "========================================"

    # Krok 1: kodowanie danych
    echo "[ENCODE] ${name}"

    python -u encode.py \
        --dataset assistments12 \
        "${params[@]}"

    # Krok 2: uruchomienie DAS3H dla każdego d
    for d in 0 5 20; do
        echo
        echo "[DAS3H] Model: ${name}, d=${d}"

        python -u das3h.py "$data_file" \
            --dataset assistments12 \
            --d "$d" \
            "${params[@]}"
    done
}

# 1. DAS3H: X-uiswat1.npz
run_model "DAS3H" "uiswat1" \
    --users --items --skills --wins --attempts --tw_kc

# 2. DASH: X-uiwat2.npz
run_model "DASH" "uiwat2" \
    --users --items --wins --attempts --tw_items

# 3. IRT/MIRT: X-ui.npz
run_model "IRT/MIRT" "ui" \
    --users --items

# 4. PFA: X-swf.npz
run_model "PFA" "swf" \
    --skills --wins --fails

# 5. AFM: X-sa.npz
run_model "AFM" "sa" \
    --skills --attempts

echo
echo "Wszystkie eksperymenty zakończone."
