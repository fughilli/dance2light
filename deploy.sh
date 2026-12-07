#!/usr/bin/env bash
# Deploy the sensing box config: evaluate on this Mac, build ON THE BOX (native
# x86 + its GPU driver build), activate with `test` first, confirm SSH still
# works with the pinned host key, then make it the boot default.
#
#   ./deploy.sh [HOST] [ATTR]     HOST default 192.168.100.7, ATTR fugstudio-renderbox
#   DRY=1 ./deploy.sh             evaluate + build only, no activation
set -euo pipefail
HOST="${1:-192.168.100.7}"
ATTR="${2:-fugstudio-renderbox}"
HERE="$(cd "$(dirname "$0")" && pwd)"
KEY="${SBC_DEPLOY_KEY:-$HOME/Projects/git_checkouts/sbc-deploy/examples/hello-amd64/secrets/deploy_key}"
SSHO=(-i "$KEY" -o IdentitiesOnly=yes -o BatchMode=yes -o ConnectTimeout=10
      -o StrictHostKeyChecking=yes -o HostKeyAlias=fugstudio-renderbox.local)
export NIX_SSHOPTS="${SSHO[*]}"
remote() { ssh "${SSHO[@]}" "root@$HOST" "$@"; }

echo "==> Identity check on $HOST"
remote 'test "$(cat /sys/class/net/wlp5s0/address)" = 8c:c6:81:d1:56:73 && echo "    ok: $(hostname), gen $(readlink /nix/var/nix/profiles/system)"'

echo "==> Evaluating .#nixosConfigurations.$ATTR"
DRV=$(nix --extra-experimental-features 'nix-command flakes' eval --raw \
  "path:$HERE#nixosConfigurations.$ATTR.config.system.build.toplevel.drvPath")
echo "    $DRV"

echo "==> Copying derivations to the box"
nix --extra-experimental-features nix-command copy --derivation --to "ssh-ng://root@$HOST" "$DRV"

echo "==> Building on the box"
LOG="$HERE/.deploy-build.log"
if ! OUT=$(remote "set -o pipefail; nix-store --realise '$DRV' --option substituters https://cache.nixos.org 2>&1 | tail -n 300 >&2 && nix-store -q --outputs '$DRV'" 2>"$LOG"); then
  grep -E '^error|failed' "$LOG" | tail -15 >&2
  echo "!! Build failed on the box (full log: $LOG). Nothing activated." >&2
  exit 1
fi
echo "    $OUT"
[ -n "${DRY:-}" ] && { echo "==> DRY: built, not activated"; exit 0; }

echo "==> Activating (test: not yet the boot default)"
remote "$OUT/bin/switch-to-configuration test" || echo "    (activation reported errors; checking access)"

echo "==> Checking SSH access after activation"
for i in 1 2 3 4 5 6; do remote true 2>/dev/null && ok=1 && break; sleep 5; done
[ -n "${ok:-}" ] || { echo "!! SSH lost after test activation; reboot the box to return to the previous generation." >&2; exit 1; }

echo "==> Making it the boot default"
remote "nix-env -p /nix/var/nix/profiles/system --set '$OUT' && $OUT/bin/switch-to-configuration boot && readlink /nix/var/nix/profiles/system"
echo "==> Done."
