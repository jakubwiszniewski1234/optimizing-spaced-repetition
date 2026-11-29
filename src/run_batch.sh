#!/usr/bin/env bash
set -e

DATASET=""
ALGO=""
ITER=""
CPU_FLAG=""
FOLD=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --dataset)
            DATASET="$2"
            shift 2
            ;;
        --dataset=*)
            DATASET="${1#*=}"
            shift
            ;;
        --iter)
            ITER="$2"
            shift 2
            ;;
        --iter=*)
            ITER="${1#*=}"
            shift
            ;;
        --cpu)
            CPU_FLAG="--cpu"
            shift
            ;;
        --irt|--pfa|--das3h|--das3h-cj|--best-lr)
            if [[ -n "$ALGO" ]]; then
                echo "Error: Only one algorithm flag can be specified at a time."
                exit 1
            fi
            ALGO="$1"
            shift
            ;;
        --starting-fold)
            FOLD="$2"
            shift 2
            ;;
        *)
            echo "Unknown argument: $1"
            exit 1
            ;;
    esac
done

if [[ -z "$DATASET" ]]; then
    echo "Error: --dataset is required."
    exit 1
fi

if [[ -z "$ALGO" ]]; then
    echo "Error: One algorithm flag (--irt, --pfa, --das3h, --das3h-cj, --best-lr) is required."
    exit 1
fi

TRAIN_ARGS=(--dataset "$DATASET" "$ALGO")
if [[ -n "$ITER" ]]; then
    TRAIN_ARGS+=(--iter "$ITER")
fi
if [[ -n "$CPU_FLAG" ]]; then
    TRAIN_ARGS+=("$CPU_FLAG")
fi

python encode_batch.py --starting-fold "$FOLD" --dataset "$DATASET" "$ALGO" 
python train_lr.py "${TRAIN_ARGS[@]}"
