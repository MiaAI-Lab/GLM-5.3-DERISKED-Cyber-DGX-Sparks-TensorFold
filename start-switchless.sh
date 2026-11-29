#!/usr/bin/env bash
# Serve this recipe on four DGX Sparks cabled as a ring without a switch (./start.sh is the switch variant). Cable the
# Sparks in rank order, rank 0 - rank 1 - rank 2 - rank 3 - rank 0, each Spark's two CX7 ports to its two neighbours,
# one subnet per cable, and list WORKER, WORKER2 and WORKER3 (scripts/local.sh) in that order. scripts/tp6.sh finds
# the ring, refuses a start when the workers are not in its order, and writes each rank an NCCL graph file so every
# ring channel runs over a cable; NCCL runs its ring algorithm and the ranks across the ring are reached through a
# neighbour. Set FABRIC_PEER<i> for a worker across the ring to its address on a neighbour's subnet (rank 2's
# address on the subnet it shares with rank 3, for example), so its NFS mount goes out that cable; the checkpoint is
# exported by this Spark to the other three.
#
# MASTER_ADDR must be an address of this Spark every worker reaches. Without one this script uses this Spark's
# Tailscale IPv4 when tailscale is up (a LAN address two Sparks behind different routers cannot reach each other is a
# common reason to run a ring), else start-tp6-main.sh's default-route address.
#
# ROCE_MESH is off: the mesh's one-shot writes go to every peer, and on a ring no cable reaches the ranks across it.
# ROCE_RING=1 (default) carries the decode all-gathers by the engine's RoCE ring all-gather instead, neighbours
# relaying to the rank across; NCCL's ring algorithm carries the prompt exchanges. ROCE_RING=0: NCCL carries everything.
#
# Usage: ./start-switchless.sh [restart]   (./stop.sh stops it; DRY_RUN=1 ./start-switchless.sh prints the ring it
# finds and every rank's command, and changes nothing)
set -euo pipefail
case "${1:-}" in
  help|-h|--help) awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; exit 0 ;;
esac
export FABRIC_EXPECT=ring
export ROCE_MESH=0
if [[ -z "${MASTER_ADDR:-}" ]] && command -v tailscale >/dev/null 2>&1; then
  MASTER_ADDR=$(tailscale ip -4 2>/dev/null | head -1) || true
  [[ -z "$MASTER_ADDR" ]] || export MASTER_ADDR
fi
exec "$(dirname -- "$(readlink -f -- "$0")")/start.sh" "$@"
