#!/bin/bash
# v7 (plan_v7/PLAN.md, RULE_PREREG.md): wave 1 = k010 / k010_f050 seeds 3-5; interim verdict; wave 2 = k010_cb build,
# checks, seeds 0-5; final verdict. Run inside tmux t22v7_main; log _workspace/run_v7.log.
cd .
PY=python
USV=usvsim
KIT="../kit/track2-kit"
export PYTHONDONTWRITEBYTECODE=1
RULE=_workspace/plan_v7/RULE_PREREG.md
RULE_SHA=501d61583295b862012a3bf0b6f2c4d1791ff7671c1f41190955140e787c3c49
W=_workspace
MIB=2100
ORDER=(1 2 3 0)
declare -A CAP=([0]=1 [3]=1)

log() { echo "$(date -u +%FT%TZ) $*"; }

check_rule() {
    [ "$(sha256sum $RULE | cut -d' ' -f1)" = "$RULE_SHA" ] || { log "RULE_PREREG sha256 changed -- abort"; exit 1; }
}

absent() {   # tag seeds...: no model and no nominal eval result for any of the seeds
    local t=$1; shift
    for s in "$@"; do
        for f in $W/models/${t}_s$s.pt $W/eval/${t}_dev_sim21_a0_s$s.json $W/eval/${t}_final_sim21_a0_s$s.json; do
            [ -e "$f" ] && { log "exists, not overwriting: $f -- abort"; exit 1; }
        done
    done
}

slots() {    # GPU ids for up to $1 processes: free MiB / $MIB per GPU; 1 and 2 first, then 3, then 0 (0 and 3 at most 1)
    local n=$1 out=() g free c
    declare -A left
    for g in "${ORDER[@]}"; do
        free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $g)
        c=$((free / MIB)); [ -n "${CAP[$g]}" ] && [ $c -gt ${CAP[$g]} ] && c=${CAP[$g]}
        left[$g]=$c
        log "gpu $g free $free MiB -> $c slots" >&2
    done
    local grp
    for grp in "1 2" 3 0; do      # GPUs 1 and 2 alternately first, then 3, then 0
        while [ ${#out[@]} -lt $n ]; do
            local added=0
            for g in $grp; do
                [ ${#out[@]} -ge $n ] && break
                [ ${left[$g]} -gt 0 ] && { out+=($g); left[$g]=$((left[$g] - 1)); added=1; }
            done
            [ $added = 0 ] && break
        done
    done
    echo "${out[@]}"
}

train_eval() {   # jobs "tag:seed" ...; each: train + nominal dev/final, 6 rollout workers (6 x 6 = 36 <= 40)
    local jobs=("$@")
    while [ ${#jobs[@]} -gt 0 ]; do
        local gs=($(slots ${#jobs[@]}))
        if [ ${#gs[@]} = 0 ]; then log "no GPU slot, retry in 60 s"; sleep 60; continue; fi
        local pids=() i
        for i in "${!gs[@]}"; do
            local t=${jobs[$i]%%:*} s=${jobs[$i]##*:} id
            id=${t#submission_noisy_}
            log "start $t s$s on gpu ${gs[$i]}"
            ( st=$(date +%s)
              CUDA_VISIBLE_DEVICES=${gs[$i]} $PY -m t22.evaluate --dataset $t --set dev final --seeds $s --workers 6 \
                  > $W/eval_v7_${id}_s$s.log 2>&1
              rc=$?
              log "DONE $t s$s exit $rc $(( $(date +%s) - st )) s" ) &
            pids+=($!)
            sleep 20
        done
        wait "${pids[@]}"
        jobs=("${jobs[@]:${#gs[@]}}")
    done
}

verdict() {   # out file
    check_rule
    { echo "<!-- generated $(date -u +%FT%TZ) UTC ($(TZ=Asia/Seoul date '+%F %H:%M KST')); RULE_PREREG sha256 $RULE_SHA (checked before and after) -->"
      $PY $W/checks/paired_compare_v7.py; echo "exit $?"; } > "$1" 2>&1
    check_rule
    log "verdict written: $1"
}

check_rule
log "=== wave 1"
absent submission_noisy_k010 3 4 5
absent submission_noisy_k010_f050 3 4 5
train_eval submission_noisy_k010_f050:3 submission_noisy_k010:3 submission_noisy_k010_f050:4 submission_noisy_k010:4 \
           submission_noisy_k010_f050:5 submission_noisy_k010:5
log "=== wave 1 done"
verdict $W/plan_v7/VERDICT_0230.md

log "=== wave 2: k010_cb build and checks"
T=submission_noisy_k010_cb
for p in $T $W/noisy_k010_cb $W/det_v7_k010_cb $W/det_v7_k010_cb_tr; do
    [ -e $p ] && { log "exists: $p -- abort wave 2"; verdict $W/plan_v7/VERDICT_FINAL.md; exit 1; }
done
absent $T 0 1 2 3 4 5
step() {   # name log cmd...
    local name=$1 lg=$2; shift 2
    local st=$(date +%s)
    "$@" > $lg 2>&1
    local rc=$?
    log "$name exit $rc $(( $(date +%s) - st )) s"
    return $rc
}
ok=1
step GEN $W/gen_v7_noisy_k010_cb.log $PY -m t22.noisy --config configs/noisy_k010_cb.json --out $T --trace $W/noisy_k010_cb --workers 36 || ok=0
[ $ok = 1 ] && { step REGRESS $W/check_v7_regress_k010_cb.log $PY $W/checks/check_noisy.py regress configs/noisy_k010_cb.json || ok=0; }
[ $ok = 1 ] && { step DATASET $W/check_v7_dataset_k010_cb.log $PY $W/checks/check_noisy.py dataset $T configs/noisy_k010_cb.json $W/noisy_k010_cb || ok=0; }
[ $ok = 1 ] && { step DET_GEN $W/det_v7_gen_k010_cb.log $PY -m t22.noisy --config configs/noisy_k010_cb.json --out $W/det_v7_k010_cb --trace $W/det_v7_k010_cb_tr --workers 36 || ok=0; }
[ $ok = 1 ] && { step DET $W/check_v7_det_k010_cb.log $PY $W/checks/check_noisy.py det $T $W/noisy_k010_cb $W/det_v7_k010_cb $W/det_v7_k010_cb_tr || ok=0; }
[ $ok = 1 ] && { step VALIDATE $W/validate_v7_noisy_k010_cb.log $USV validate-dataset $T || ok=0; }
[ $ok = 1 ] && { step KIT_TEST $W/kit_test_v7.log bash -c "cd \"$KIT\" && $PY tests/test_dataset.py" || ok=0; }
if [ $ok = 1 ]; then
    log "=== wave 2: k010_cb training seeds 0-5"
    train_eval $T:0 $T:1 $T:2 $T:3 $T:4 $T:5
    log "=== wave 2 done"
else
    log "=== wave 2 checks FAILED -- no training"
fi
verdict $W/plan_v7/VERDICT_FINAL.md
log "QUEUE_DONE"
