#!/usr/bin/env bash
# world 3, manual -lw: rank 2 on SRV1 (CPU), rank 1 on this host (CPU),
# rank 0 here (GPU/master). ring order of the window is [1, 2, 0]
set -euo pipefail
cd "$(dirname "$0")/../.."

BIN=${BIN:-.}
MODEL=${MODEL:-../qwen2.5-0.5b-instruct-q4_k_m.gguf}
LW=${LW:-8,8,8}
NGL=${NGL:--ngl 8}
MASTER_IP=${MASTER_IP:-172.16.29.3}
SRV1_SSH=${SRV1_SSH:-root@172.16.29.5}
SRV1_IP=${SRV1_IP:-172.16.29.5}
SRV1_DIR=${SRV1_DIR:-/root/prima}
SRV1_MODEL=${SRV1_MODEL:-qwen2.5-0.5b-instruct-q4_k_m.gguf}
EXPECT=${EXPECT:-'The capital of France is Paris. It is the largest city in'}
LOG1=${LOG1:-/tmp/smoke-world3-rank1.log}
LOG0=${LOG0:-/tmp/smoke-world3-rank0.log}

UNIT=prima-smoke-r2
DATA_PORT=$((9000 + 2)); SIG_PORT=$((10000 + 2))

ssh "$SRV1_SSH" "pkill -x llama-cli; systemctl reset-failed $UNIT 2>/dev/null; \
    systemd-run --unit=$UNIT --collect bash -c 'cd $SRV1_DIR && exec ./llama-cli -m $SRV1_MODEL -c 256 \
    --world 3 --rank 2 --master $MASTER_IP --next $MASTER_IP -lw $LW -t 4 </dev/null >/tmp/prima-r2.log 2>&1'"

# readiness: wait until rank 2's ZMQ endpoints are listening
ready=0
for _ in $(seq 1 90); do
    if ssh "$SRV1_SSH" "ss -tln | grep -q ':$DATA_PORT ' && ss -tln | grep -q ':$SIG_PORT '"; then ready=1; break; fi
    sleep 2
done
[ "$ready" -eq 1 ] || { ssh "$SRV1_SSH" "systemctl stop $UNIT" 2>/dev/null; echo "world3-cross: rank 2 not ready (see /tmp/prima-r2.log on srv1)"; exit 1; }

"$BIN/llama-cli" -m "$MODEL" -c 256 --world 3 --rank 1 \
    --master 127.0.0.1 --next "$SRV1_IP" -lw "$LW" -t 2 </dev/null > "$LOG1" 2>&1 &
worker=$!
sleep 3

set +e
timeout 180 "$BIN/llama-cli" -m "$MODEL" -c 256 -n 8 --temp 0 \
    -p 'The capital of France is' --world 3 --rank 0 \
    --master 127.0.0.1 --next "$MASTER_IP" -lw "$LW" $NGL </dev/null > "$LOG0" 2>&1
rc=$?
set -e

sleep 2
kill "$worker" 2>/dev/null || true
wait "$worker" 2>/dev/null || true
ssh "$SRV1_SSH" "systemctl stop $UNIT 2>/dev/null; pkill -x llama-cli || true" || true

[ "$rc" -eq 0 ] || { echo "world3-cross: master exited $rc (see $LOG0)"; exit 1; }
grep -qF "$EXPECT" "$LOG0" || { echo "world3-cross: FAIL (see $LOG0)"; tail -20 "$LOG0"; exit 1; }
echo "world3-cross: OK"
