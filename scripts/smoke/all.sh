#!/usr/bin/env bash
# run the whole smoke set
#   ./scripts/smoke/all.sh            - local tests only
#   SRV1_SSH=root@host ./scripts/smoke/all.sh  - add the cross-machine tests
set -uo pipefail
cd "$(dirname "$0")/../.."

rc=0
for t in world1 world2-local server; do
    echo "=== $t ==="
    "./scripts/smoke/$t.sh" || rc=1
done

if [ -n "${SRV1_SSH:-}" ]; then
    for t in world2-cross world3-cross; do
        echo "=== $t ==="
        "./scripts/smoke/$t.sh" || rc=1
    done
else
    echo "=== world2-cross/world3-cross: skipped (set SRV1_SSH to run) ==="
fi

exit "$rc"
