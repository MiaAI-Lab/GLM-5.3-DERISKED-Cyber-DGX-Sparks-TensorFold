#!/usr/bin/env bash
# ROCE_RING on a ring of four: every rank gets TF_ROCE=1, TF_ROCE_RING=1 and TF_ROCE_HCA as its device toward the
# previous rank then the one toward the next (roce_ring.zig's order), one device a cable. Off the ring, or with
# ROCE_RING=0, a rank gets TF_ROCE=0 and nothing else; a RANK_EXTRA_ENV word still comes last; a rank with no device
# toward a neighbour stops the start.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
fails=0
# rank_roce <fabric> <ROCE_RING> <rank> <extra word> <drop "r s" from TOWARD>: the rank's TF_ROCE* words, in order
rank_roce() {
  env -i PATH="$PATH" HOME="$HOME" TP=4 WORKER=user@host F="$1" ROCE_RING="$2" R="$3" EXTRA="$4" DROP="$5" bash -c '
    source scripts/prepare.sh
    source scripts/tp6.sh
    FABRIC=$F; NCCL_CHANNELS=4; NCCL_PORT=29583; LINK_HEAD_ADDR[1]=10.80.0.1
    for r in 0 1 2 3; do NODE_HCAS[r]=rocep1s0f0,rocep1s0f1,roceP2p1s0f0,roceP2p1s0f1; NODE_GID[r]=3; NODE_DEV[r]=eth0; done
    # cabled port to like port: which port faces the previous rank alternates around the ring
    TOWARD["0 3"]=rocep1s0f0,roceP2p1s0f0; TOWARD["0 1"]=rocep1s0f1,roceP2p1s0f1
    TOWARD["1 0"]=rocep1s0f1,roceP2p1s0f1; TOWARD["1 2"]=rocep1s0f0,roceP2p1s0f0
    TOWARD["2 1"]=rocep1s0f0,roceP2p1s0f0; TOWARD["2 3"]=rocep1s0f1,roceP2p1s0f1
    TOWARD["3 2"]=rocep1s0f1,roceP2p1s0f1; TOWARD["3 0"]=rocep1s0f0,roceP2p1s0f0
    [[ -z "$DROP" ]] || unset "TOWARD[$DROP]"
    RANK_EXTRA_ENV_ARGS=(); [[ -z "$EXTRA" ]] || RANK_EXTRA_ENV_ARGS=("$EXTRA")
    tp6_rank_env "$R"
    out=""
    for w in "${RANK_ENV[@]}"; do [[ "$w" != TF_ROCE* ]] || out+="${out:+ }$w"; done
    printf "%s" "$out"'
}
check() { # check <name> <want> <fabric> <ROCE_RING> <rank> [extra] [drop]
  local got rc err
  err=$(mktemp)
  got=$(rank_roce "$3" "$4" "$5" "${6:-}" "${7:-}" 2>"$err") && rc=0 || rc=$?
  if (( rc != 0 )) && grep -q 'E_FABRIC' "$err"; then got=refused; elif (( rc != 0 )); then got="error $rc: $(head -1 "$err")"; fi
  rm -f -- "$err"
  if [[ "$got" == "$2" ]]; then echo "ring-roce: $1: pass"; else echo "ring-roce: $1: FAIL (got $got, want $2)" >&2; fails=1; fi
}
check 'rank 0: previous then next' 'TF_ROCE=1 TF_ROCE_RING=1 TF_ROCE_HCA=rocep1s0f0,rocep1s0f1' ring 1 0
check 'rank 1: the ports swap' 'TF_ROCE=1 TF_ROCE_RING=1 TF_ROCE_HCA=rocep1s0f1,rocep1s0f0' ring 1 1
check 'rank 3 wraps to rank 0' 'TF_ROCE=1 TF_ROCE_RING=1 TF_ROCE_HCA=rocep1s0f1,rocep1s0f0' ring 1 3
check 'ROCE_RING=0 keeps NCCL' 'TF_ROCE=0' ring 0 2
check 'a switch keeps TF_ROCE=0' 'TF_ROCE=0' mesh 1 2
check 'a RANK_EXTRA_ENV word comes last' 'TF_ROCE=1 TF_ROCE_RING=1 TF_ROCE_HCA=rocep1s0f0,rocep1s0f1 TF_ROCE_RING=0' ring 1 2 TF_ROCE_RING=0
check 'no device toward a neighbour is refused' refused ring 1 2 '' '2 3'
exit $fails
