#!/bin/sh
set -eu
export PATH=/usr/sbin:/usr/bin:/sbin:/bin
cd "$(dirname "$0")"

kheaders_src=${TRACEKV_KHEADERS_SRC:-}
account=""
while [ "$#" -gt 0 ]; do
    case "$1" in
        --kheaders-src)
            if [ "$#" -lt 2 ]; then
                echo "Missing value for --kheaders-src" >&2
                exit 2
            fi
            kheaders_src=$2
            shift 2
            ;;
        --kheaders-src=*)
            kheaders_src=${1#--kheaders-src=}
            shift
            ;;
        -*)
            echo "Unknown option: $1" >&2
            exit 2
            ;;
        *)
            if [ -n "$account" ]; then
                echo "Unexpected extra argument: $1" >&2
                exit 2
            fi
            account=$1
            shift
            ;;
    esac
done

account=${account:-${SUDO_USER:-}}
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

# --- BEGIN KHEADERS HELPERS ---
is_trusted_path_entry() {
    entry=$1
    expect=$2
    [ ! -L "$entry" ] && [ -e "$entry" ] || return 1
    case "$expect" in
        dir) [ -d "$entry" ] || return 1 ;;
        file) [ -f "$entry" ] || return 1 ;;
    esac
    [ "$(stat -c %u:%g "$entry")" = "0:0" ] || return 1
    if [ -n "$(find "$entry" -maxdepth 0 -perm /022 -print -quit)" ]; then
        return 1
    fi
    return 0
}

is_trusted_ancestors() {
    target=$1
    case "$target" in
        /*) ;;
        *) return 1 ;;
    esac
    case "/$target/" in
        */../*|*/./*) return 1 ;;
    esac
    cur=$target
    while [ "$cur" != "/" ] && [ "${cur%/}" != "$cur" ]; do
        cur=${cur%/}
    done
    while [ "$cur" != "/" ]; do
        is_trusted_path_entry "$cur" dir || return 1
        parent=$(dirname "$cur")
        if [ "$parent" = "$cur" ]; then
            break
        fi
        cur=$parent
    done
    is_trusted_path_entry "/" dir || return 1
    return 0
}

is_trusted_kheaders() {
    cand=$1
    mode=${2:-source}
    is_trusted_ancestors "$cand" || return 1
    is_trusted_path_entry "$cand/include" dir || return 1
    is_trusted_path_entry "$cand/include/linux" dir || return 1
    is_trusted_path_entry "$cand/include/linux/kconfig.h" file || return 1
    is_trusted_path_entry "$cand/include/generated" dir || return 1
    if [ "$mode" = "full" ]; then
        if [ -n "$(find "$cand" \( -type l -o ! -uid 0 -o ! -gid 0 -o -perm /022 -o \( ! -type d ! -type f \) \) -print -quit)" ]; then
            return 1
        fi
    else
        if [ -n "$(find "$cand/include/generated" \( -type l -o ! -uid 0 -o ! -gid 0 -o -perm /022 -o \( ! -type d ! -type f \) \) -print -quit)" ]; then
            return 1
        fi
    fi
    return 0
}

install_kheaders_tree() {
    src=$1
    target_dir=$2
    rm -rf "$target_dir"
    install -d -o root -g root -m 0755 "$target_dir/include/linux"
    install -o root -g root -m 0644 "$src/include/linux/kconfig.h" "$target_dir/include/linux/kconfig.h"
    cp -RL --no-preserve=ownership "$src/include/generated" "$target_dir/include/"
    chown -R root:root "$target_dir"
    chmod -R go-w "$target_dir"
}

find_trusted_system_headers() {
    for cand in /usr/src/linux-headers-*; do
        if is_trusted_kheaders "$cand" source; then
            printf '%s\n' "$cand"
            return 0
        fi
    done
    return 1
}

sync_kheaders() {
    target_dir=$1
    explicit_src=$2
    system_kconfig=$3
    if [ -f "$system_kconfig" ]; then
        return 0
    fi
    if [ -n "$explicit_src" ]; then
        if ! is_trusted_kheaders "$explicit_src" source; then
            echo "Refusing untrusted TRACEKV_KHEADERS_SRC ($explicit_src): require absolute root:root directory (including ancestors), no symlinks, no go-w permissions, with include/linux/kconfig.h and include/generated." >&2
            return 2
        fi
        install_kheaders_tree "$explicit_src" "$target_dir"
        echo "Installed trusted kernel headers from $explicit_src to $target_dir"
        return 0
    fi
    if cand=$(find_trusted_system_headers); then
        install_kheaders_tree "$cand" "$target_dir"
        echo "Installed trusted kernel headers from $cand to $target_dir"
        return 0
    fi
    if [ -e "$target_dir" ] || [ -L "$target_dir" ]; then
        if is_trusted_kheaders "$target_dir" full; then
            echo "Preserving existing trusted kernel headers at $target_dir"
            return 0
        fi
        echo "Warning: existing $target_dir failed trusted kheaders validation (root:root, no symlinks, go-w); ebpf_service.py will ignore it. Provide a trusted directory via TRACEKV_KHEADERS_SRC or --kheaders-src." >&2
        return 0
    fi
    echo "Notice: no trusted /usr/src/linux-headers-* found (common on WSL2). If bpftrace requires kernel headers, provide a root:root non-writable directory without symlinks via TRACEKV_KHEADERS_SRC=/path/to/headers or --kheaders-src /path/to/headers." >&2
    return 0
}
# --- END KHEADERS HELPERS ---

sync_kheaders "$dest/kheaders" "$kheaders_src" "/lib/modules/$(uname -r)/build/include/linux/kconfig.h"
install -o root -g root -m 0644 tracekv-ebpf@.service "$units/"
tmp=$(mktemp)
trap 'rm -f "$tmp"' EXIT
sed "s/@TRACEKV_USER@/$account/" tracekv-ebpf.socket > "$tmp"
install -o root -g root -m 0644 "$tmp" "$units/tracekv-ebpf.socket"
systemctl daemon-reload
systemctl enable tracekv-ebpf.socket
systemctl restart tracekv-ebpf.socket
systemctl is-active tracekv-ebpf.socket
