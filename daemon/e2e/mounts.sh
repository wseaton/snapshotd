#!/bin/bash
# Run inside a disposable privileged Linux container with snapshotd on PATH.
# Checks actual kernel mount permissions, including nested mounts and the
# separate node-side write access used by CRIU dump.
set -euo pipefail
root=$(mktemp -d)
mkdir -p "$root/source/nested" "$root/target"
echo original > "$root/source/tool"
mount -t tmpfs none "$root/source/nested"
echo nested > "$root/source/nested/file"
snapshotd inject --pid "$$" --source "$root/source" --target "$root/target"
reject_write() {
  if (echo modified > "$1") 2>/dev/null; then
    echo "FAIL: workload could write $1" >&2
    exit 1
  fi
}
reject_write "$root/target/tool"
reject_write "$root/target/new"
reject_write "$root/target/nested/file"
# Sealing the injected clone must not seal the node's source.
echo daemon > "$root/source/tool"
test "$(cat "$root/target/tool")" = daemon
# Capture writes through the node-side source, never through the donor mount.
echo checkpoint > "$root/source/pages.img"
test "$(cat "$root/source/pages.img")" = checkpoint
reject_write "$root/target/pages.img"
# Publishing a staging directory must not leave a writable donor alias.
mv "$root/source" "$root/published"
reject_write "$root/target/pages.img"
test "$(cat "$root/published/pages.img")" = checkpoint
echo "PASS: injected mounts stay read-only; node writes work"
