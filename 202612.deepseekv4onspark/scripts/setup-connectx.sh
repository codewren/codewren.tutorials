#!/usr/bin/env bash
# Give a box's two cabled ConnectX interfaces fixed IPs (decision D10 in README.md).
# Run once on each box, with that box's own addresses:
#   box 1: sudo ./setup-connectx.sh 10.0.10.1/24 10.0.20.1/24
#   box 2: sudo ./setup-connectx.sh 10.0.10.2/24 10.0.20.2/24
# Pick ranges that no other network on the boxes uses.
# Safe to re-run: it replaces its own profiles only. Other networks are not touched.
set -euo pipefail
[ $# = 2 ] || { echo "usage: sudo $0 <link-A-ip/prefix> <link-B-ip/prefix>" >&2; exit 1; }
[ "$(id -u)" = 0 ] || { echo "run with sudo" >&2; exit 1; }
for spec in "cx7-a enp1s0f0np0 $1" "cx7-b enP2p1s0f0np0 $2"; do
  set -- $spec
  nmcli -t -f NAME con show | grep -qx "$1" && nmcli con delete "$1" >/dev/null
  nmcli con add type ethernet con-name "$1" ifname "$2" \
    ipv4.method manual ipv4.addresses "$3" ipv4.never-default yes \
    ipv6.method disabled 802-3-ethernet.mtu 9000 \
    connection.autoconnect yes connection.autoconnect-priority 100 >/dev/null
  nmcli con up "$1" >/dev/null
  echo "$2 -> $3: $(ip -4 -br addr show "$2" | awk '{print $3}'), $(ip link show "$2" | grep -o 'mtu [0-9]*')"
done
