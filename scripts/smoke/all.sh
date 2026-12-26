#!/usr/bin/env bash
# run the whole smoke set
#   ./scripts/smoke/all.sh            - local tests only
#   SRV1_SSH=root@host ./scripts/smoke/all.sh  - add the cross-machine tests
set -uo pipefail
cd "$(dirname "$0")/../.."

rc=0

cleanup() {
    # leftover processes hold the ring ports and either deadlock the next run
    # (master's device-info goes to the stale peer) or feed it stale teardown
    # topology messages (GGML_ASSERT(msgs.size()==1)) — kill them hard so no
    # dying process can emit into the next test's freshly bound sockets
    pkill -9 -x llama-server 2>/dev/null || true
    pkill -9 -x llama-cli 2>/dev/null || true
    sleep 1
}
cleanup

for t in newops world1 world2-local tiny qwen35 qwen35moe qwen35-state qwen35-server server; do
    echo "=== $t ==="
    "./scripts/smoke/$t.sh" || rc=1
    cleanup
done

if [ -n "${SRV1_SSH:-}" ]; then
    for t in world2-cross world3-cross; do
        echo "=== $t ==="
        "./scripts/smoke/$t.sh" || rc=1
        cleanup
    done
else
    echo "=== world2-cross/world3-cross: skipped (set SRV1_SSH to run) ==="
fi

exit "$rc"
