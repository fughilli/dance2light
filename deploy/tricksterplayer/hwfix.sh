#!/usr/bin/env bash
# Boot-time fixups for a box installed from sbc-deploy's amd64 install USB (the second
# searchlight controller), without touching its NixOS config:
#   - that system ships no linux-firmware, so the Wi-Fi (RTL8821CE) and the Vega GPU have none:
#     point the kernel's firmware loader at the full set install.sh built (fw -> linux-firmware
#     + wireless-regdb) and reload the Wi-Fi driver
#   - it boots with nomodeset, so amdgpu stays out and the bridge's OpenCL depth decode has no
#     GPU: load amdgpu with modeset=1 (amdgpu's own override of nomodeset)
#   - nomodeset also stops amdgpu loading at all on this kernel (amdgpu_init refuses, modeset=1 or
#     not), so drop it from the boot entries (backup *.conf.nomodeset); takes effect at the next boot.
#     Re-checked every boot, so a later system update can't quietly bring it back.
#   - its hostname is the install USB's (fugstudio-renderbox, which is the render box's name):
#     set this box's own, from /var/lib/ci-sensing/demo/hostname
set -u
export PATH=/run/current-system/sw/bin:$PATH
FW=/root/dance2light/fw/lib/firmware
if [ -d "$FW" ]; then
  echo -n "$FW" > /sys/module/firmware_class/parameters/path
  for m in rtw88_8821ce rtw89_8852ae iwlwifi; do        # whichever Wi-Fi driver this box uses
    if lsmod | grep -q "^$m "; then modprobe -r "$m"; modprobe "$m"; echo "hwfix: reloaded $m with firmware"; fi
  done
  if ! lsmod | grep -q '^amdgpu '; then
    modprobe amdgpu modeset=1 && echo "hwfix: amdgpu loaded" || echo "hwfix: amdgpu failed to load"
  fi
  udevadm settle -t 10 || true
else
  echo "hwfix: no firmware at $FW (run install.sh)"
fi
for e in /boot/loader/entries/*.conf; do
  [ -f "$e" ] && grep -q '^options .*\bnomodeset\b' "$e" || continue
  [ -f "$e.nomodeset" ] || cp "$e" "$e.nomodeset"
  sed -i '/^options /s/ nomodeset\b//' "$e" && echo "hwfix: removed nomodeset from $(basename "$e") (reboot to load amdgpu)"
done
if [ -s /var/lib/ci-sensing/demo/hostname ]; then
  n=$(tr -dc 'a-zA-Z0-9-' < /var/lib/ci-sensing/demo/hostname)
  if [ -n "$n" ]; then
    # NetworkManager re-applies the read-only static name (/etc/hostname, from the NixOS config)
    # whenever a connection changes; tell it to leave the hostname alone
    mkdir -p /etc/NetworkManager/conf.d
    if [ ! -f /etc/NetworkManager/conf.d/d2l-hostname.conf ]; then
      printf '[main]\nhostname-mode=none\n' > /etc/NetworkManager/conf.d/d2l-hostname.conf
      systemctl is-active -q NetworkManager && nmcli general reload conf 2>/dev/null || true
    fi
    hostname "$n" && echo "hwfix: hostname $n"
  fi
fi
ls /dev/dri 2>/dev/null | tr '\n' ' '; echo
