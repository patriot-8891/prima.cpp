#!/usr/bin/env bash
# world 2, manual -lw, cross-machine: rank 1 on SRV1, rank 0 (master) here
#
# requires: ssh access to the worker ($SRV1_SSH) and the same binary + model
#           there ($SRV1_DIR), e.g. rsynced with --exclude '*.o'
set -euo pipefail
cd "$(dirname "$0")/../.."

BIN=${BIN:-.}
MODEL=${MODEL:-../qwen2.5-0.5b-instruct-q4_k_m.gguf}
LW=${LW:-16,8}
NGL=${NGL:--ngl 16}
MASTER_IP=${MASTER_IP:-172.16.29.3}
SRV1_IP=${SRV1_IP:-172.16.29.5}
SRV1_SSH=${SRV1_SSH:-root@172.16.29.5}
SRV1_DIR=${SRV1_DIR:-/root/prima}
SRV1_MODEL=${SRV1_MODEL:-qwen2.5-0.5b-instruct-q4_k_m.gguf}
EXPECT='The capital of France is Paris. It is the largest city in'
LOG=${LOG:-/tmp/smoke-world2-cross.log}

ssh "$SRV1_SSH" "cd $SRV1_DIR && nohup ./llama-cli -m $SRV1_MODEL -c 256 --world 2 --rank 1 \
    --master $MASTER_IP --next $MASTER_IP -lw $LW -t 4 </dev/null >/tmp/prima-r1.log 2>&1 & sleep 2; echo worker up"
sleep 6

timeout 300 "$BIN/llama-cli" -m "$MODEL" -c 256 -n 8 --temp 0 \
    -p 'The capital of France is' --world 2 --rank 0 \
    --master "$MASTER_IP" --next "$MASTER_IP" -lw "$LW" $NGL </dev/null > "$LOG" 2>&1

ssh "$SRV1_SSH" 'pkill -f llama-cli || true'
grep -qF "$EXPECT" "$LOG" || { echo "world2-cross: FAIL (see $LOG)"; tail -20 "$LOG"; exit 1; }
echo "world2-cross: OK"
