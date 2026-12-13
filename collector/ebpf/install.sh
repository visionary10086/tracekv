#!/bin/sh
set -eu
export PATH=/usr/sbin:/usr/bin:/sbin:/bin
cd "$(dirname "$0")"
account=${1:-${SUDO_USER:-}}
case "$account" in
    ""|*[!a-zA-Z0-9_-]*|-*) echo "Specify a local non-root username" >&2; exit 2 ;;
esac
if [ "$(id -u)" != 0 ] || [ "$(id -u "$account")" = 0 ]; then
    echo "Run as root and specify a non-root TraceKV account" >&2
    exit 2
fi
test -x /usr/bin/bpftrace
test -d /run/systemd/system
dest=/usr/local/lib/tracekv
units=/etc/systemd/system
install -d -o root -g root -m 0755 "$dest"
install -o root -g root -m 0644 protocol.py probe_registry.py telemetry_full.bt ebpf_service.py "$dest/"
install -o root -g root -m 0644 tracekv-ebpf@.service "$units/"
tmp=$(mktemp)
trap 'rm -f "$tmp"' EXIT
sed "s/@TRACEKV_USER@/$account/" tracekv-ebpf.socket > "$tmp"
install -o root -g root -m 0644 "$tmp" "$units/tracekv-ebpf.socket"
systemctl daemon-reload
systemctl enable tracekv-ebpf.socket
systemctl restart tracekv-ebpf.socket
systemctl is-active tracekv-ebpf.socket
