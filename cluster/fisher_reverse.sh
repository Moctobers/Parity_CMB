#!/bin/bash
# Reverse cumulative SNR(l_min) for the CAMB-transfer template: F with all four legs in l_min..lmax,
# for lmax = 510 and lmax = 2000 (run.py fisher --lmins). Per (lmax, experiment): one array job over
# Gauss-Legendre mu-node chunks, then a merge job that waits for it.
#
#   bash cluster/fisher_reverse.sh test       # one task (lmax 510, SO), to read "N mu nodes in T s"
#   bash cluster/fisher_reverse.sh submit     # both lmax, all EXPERIMENTS: arrays + merges
#   bash cluster/fisher_reverse.sh merge      # merge jobs only (after resubmitting missing tasks)
#   DRY_RUN=1 bash cluster/fisher_reverse.sh submit                # print the sbatch commands only
#   EXPERIMENTS=so ONLY=510 bash cluster/fisher_reverse.sh submit   # a subset
#   EXPERIMENTS=so ONLY=3000 bash cluster/fisher_reverse.sh test     # l_max = 3000 (needs data/kernels_lmax3000.npz)
#
# Run on the login node from anywhere, with the Python environment active (sbatch passes it on), or
# set ENV_SETUP. Outputs: output/fisher_transfer_<exp>_lmax<lmax>_reverse.npz, the l_min values in "L".
# A timed-out task leaves its chunk file missing; the merge then fails with "found X of N chunk files":
# resubmit those tasks with  sbatch --array=<ids> ... (the array line that DRY_RUN=1 prints), then merge.
set -euo pipefail
cd "$(dirname "$0")/.."                                 # codes_dev

EXPERIMENTS=${EXPERIMENTS:-"so planck"}
ONLY=${ONLY:-"510 2000"}                                # which lmax to run
KERNELS=${KERNELS:-}                                    # default: data/kernels_lmax2000.npz (truncated to
                                                        # lmax by run.load_model), data/kernels_lmax3000.npz for 3000
PARTITION=${PARTITION:-}
DRY_RUN=${DRY_RUN:-0}
export ENV_SETUP=${ENV_SETUP:-}

# lmax | l_min values | array tasks | time per task
JOBS=(
    "510|2 25 50 75 100 200 300 400 500|100|04:00:00"
    "2000|2 25 50 75 100 250 500 750 1000 1250 1500 1750 1900|400|08:00:00"
    "3000|2 3 25 30 50 75 100 180 250 500 750 1000 1500 2000 2500 2900|600|08:00:00"
)

mkdir -p output/slurm
opts=(--constraint=x86-64-v3)
[[ -n "$PARTITION" ]] && opts+=(--partition="$PARTITION")

submit() {                                              # sbatch, printing the job id
    if [[ "$DRY_RUN" == 1 ]]; then
        echo "[dry run] sbatch $*" >&2
        echo 0
    else
        sbatch --parsable "$@" | cut -d";" -f1
    fi
}

mode=${1:-}
[[ "$mode" =~ ^(test|submit|merge)$ ]] || { sed -n '2,17p' "$0"; exit 1; }

for job in "${JOBS[@]}"; do
    IFS='|' read -r lmax lmins n_chunks task_time <<< "$job"
    [[ " $ONLY " == *" $lmax "* ]] || continue
    for exp in $EXPERIMENTS; do
        kernels=${KERNELS:-data/kernels_lmax$(( lmax > 2000 ? lmax : 2000 )).npz}
        args=(fisher --source transfer --experiment "$exp" --lmax "$lmax" --lmins $lmins
              --kernels "$kernels" --n-chunks "$n_chunks")
        name="rev${lmax}_${exp}"
        if [[ "$mode" == test ]]; then
            id=$(submit "${opts[@]}" --array=0 --time="$task_time" --mem=4G --job-name="${name}_test" \
                 --output="output/slurm/${name}_test_%A_%a.out" cluster/run.sbatch "${args[@]}")
            echo "test task: job $id; its log ends with 'N mu nodes in T s'"
            exit 0
        fi
        dep=()
        if [[ "$mode" == submit ]]; then
            fid=$(submit "${opts[@]}" --array="0-$((n_chunks - 1))" --time="$task_time" --mem=4G \
                  --job-name="$name" --output="output/slurm/${name}_%A_%a.out" cluster/run.sbatch "${args[@]}")
            dep=(--dependency=afterany:"$fid")
        fi
        mid=$(submit "${opts[@]}" "${dep[@]}" --time=00:20:00 --mem=2G --job-name="${name}_merge" \
              --output="output/slurm/${name}_merge_%j.out" cluster/run.sbatch "${args[@]}" --merge)
        echo "$exp lmax=$lmax: ${fid:+array $fid ($n_chunks tasks), }merge $mid"
    done
done
