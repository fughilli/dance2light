#!/usr/bin/env bash
# Install the searchlight pipeline on tricksterplayer so it starts at boot. Run as root on the box
# from the repo copy at /root/dance2light (rsync the repo there first). Safe to re-run.
#
#   Kinect v2 -> kinect_bridge (depth on the Vega, OpenCL) -> pose_service (CPU, DWPose-s)
#     -> hand_demo (--point-chord) -> searchlights.py -> OSC to Neal's lights
#   searchlight_preview.py: the 3D preview, camera/detector debug view and tuning, on port 80
#
# Several controllers (one Kinect each) can share the lights' network: give each its own lights,
#   LIGHTS=1,2 bash install.sh     (default)      LIGHTS=3,4 bash install.sh     (second box)
# A box installed from sbc-deploy's amd64 install USB (no firmware, nomodeset, the USB's hostname)
# also needs the boot fixups in hwfix.sh:
#   HWFIX=1 D2L_HOSTNAME=searchlights2 LIGHTS=3,4 CONTROLLER=192.168.207.32 bash install.sh
# CONTROLLER is this trailer's light controller (unicast; multicast goes out too), default .31;
# LAN_IP: this box's fixed address on the lights' network (wired; e.g. 192.168.207.141), or empty
# for DHCP. AP=0 skips the WLED-style setup access point (wifi_fallback.sh).
# PORT its OSC port (default 8888). Both live in /var/lib/ci-sensing/demo/searchlights.env.
# The first is the left arm, the second the right. Only used when the light config doesn't exist yet;
# to change an installed box, edit /var/lib/ci-sensing/demo/searchlights.json.
#
# The box's NixOS config (the trickster's) is not touched: the units go in /etc/systemd/system.control,
# which systemd reads before /etc/systemd/system and NixOS doesn't manage, so they survive reboots and
# rebuilds. The trickster's own services are masked there too.
#
# Undo: rm -r /etc/systemd/system.control && systemctl daemon-reload && reboot
#       (removes the d2l units and unmasks sbc-tdplayer / td-camfeed); nmcli connection delete d2l-lights
set -euo pipefail
export PATH=/run/current-system/sw/bin:$PATH
export NIX_CONFIG="experimental-features = nix-command flakes"
R=/root/dance2light
LIGHTS=${LIGHTS:-1,2}
CONTROLLER=${CONTROLLER:-192.168.207.31}
PORT=${PORT:-8888}
LAN_IP=${LAN_IP:-}
AP=${AP:-1}
HWFIX=${HWFIX:-0}
cd "$R"

echo "== nix builds (GC roots under $R)"
nix-build deploy/tricksterplayer/build.nix -A kinect-bridge -o kb
nix-build deploy/tricksterplayer/build.nix -A python -o py
nix-build deploy/tricksterplayer/build.nix -A mesa-opencl -o mesa-ocl
[ "$HWFIX" = 1 ] && nix-build deploy/tricksterplayer/build.nix -A firmware -o fw

echo "== python venv"
want=$(py/bin/python -c 'import sys; print("%d.%d" % sys.version_info[:2])')
if [ -x venv/bin/python ] && [ "$(venv/bin/python -c 'import sys; print("%d.%d" % sys.version_info[:2])')" != "$want" ]; then
  echo "   python changed to $want: rebuilding the venv"; rm -rf venv
fi
[ -x venv/bin/python ] || py/bin/python -m venv --system-site-packages venv
# the venv may resolve to the bare interpreter rather than the Nix env: point it at the env's packages
py/bin/python -c 'import site; print(site.getsitepackages()[0])' > venv/lib/python$want/site-packages/d2l-nix-env.pth
venv/bin/python -c 'import numpy, cv2, onnxruntime' || { echo "venv can't import numpy/cv2/onnxruntime"; exit 1; }
venv/bin/python -c 'import rtmlib' 2>/dev/null || venv/bin/pip install -q --no-deps rtmlib
for m in yolox_nano_8xb8-300e_humanart-40f6f0d0 rtmpose-s_simcc-ucoco_dw-ucoco_270e-256x192-3fd922c8_20230728; do
  [ -f /root/.cache/rtmlib/hub/checkpoints/$m.onnx ] || echo "   note: model $m not cached yet: the first pose start downloads it (needs internet)"
done

echo "== OpenCL: rusticl (radeonsi) for the bridge"
mkdir -p ocl-vendors
lib=$(readlink -f mesa-ocl*/lib/libRusticlOpenCL.so.1)
echo "$lib" > ocl-vendors/rusticl.icd

echo "== state: /var/lib/ci-sensing/demo"
mkdir -p /var/lib/ci-sensing/demo
if [ ! -f /var/lib/ci-sensing/demo/searchlights.json ]; then
  # uncalibrated defaults (raw 0..1 = -180..+180 deg yaw, 0..90 deg elevation);
  # run searchlights.py --calibrate on site to fit heading / spans
  py/bin/python - "$LIGHTS" > /var/lib/ci-sensing/demo/searchlights.json <<'PY'
import json, sys
names = [n.strip() for n in sys.argv[1].split(',') if n.strip()]
print(json.dumps({'endpoints': 'direct', 'lights': {n: {'arm': ('left', 'right')[i % 2]} for i, n in enumerate(names)}}))
PY
fi
echo "   lights: $(cat /var/lib/ci-sensing/demo/searchlights.json)"
printf "D2L_CONTROLLER=%s\nD2L_PORT=%s\n" "$CONTROLLER" "$PORT" > /var/lib/ci-sensing/demo/searchlights.env
echo "   controller: $CONTROLLER, port $PORT"

echo "== systemd units (/etc/systemd/system.control)"
U=/etc/systemd/system.control
mkdir -p $U/multi-user.target.wants
cp deploy/tricksterplayer/units/*.service deploy/tricksterplayer/units/*.target $U/
ln -sf ../d2l.target $U/multi-user.target.wants/d2l.target
if [ "$HWFIX" = 1 ]; then
  mkdir -p $U/sysinit.target.wants
  ln -sf ../d2l-hwfix.service $U/sysinit.target.wants/d2l-hwfix.service
  [ -n "${D2L_HOSTNAME:-}" ] && echo "$D2L_HOSTNAME" > /var/lib/ci-sensing/demo/hostname
else
  rm -f $U/d2l-hwfix.service $U/sysinit.target.wants/d2l-hwfix.service
fi
for s in sbc-tdplayer.service td-camfeed.service; do ln -sf /dev/null $U/$s; done   # mask the trickster

echo "== network: wired to the lights' Linksys (no default route; multicast out this port); Wi-Fi keeps the internet"
if [ -n "$LAN_IP" ]; then IPV4=(ipv4.method manual ipv4.addresses "$LAN_IP/24"); else IPV4=(ipv4.method auto ipv4.addresses ""); fi
if ! nmcli -t -f NAME connection show | grep -qx d2l-lights; then
  eth=$(nmcli -t -f DEVICE,TYPE device | awk -F: '$2=="ethernet"{print $1; exit}')
  if [ -z "$eth" ]; then
    echo "   no Ethernet port found: skipping the lights connection"
  else
    nmcli connection add type ethernet ifname "$eth" con-name d2l-lights >/dev/null
  fi
fi
if nmcli -t -f NAME connection show | grep -qx d2l-lights; then
  nmcli connection modify d2l-lights "${IPV4[@]}" ipv4.never-default yes ipv4.routes 224.0.0.0/4 ipv6.method auto ipv6.never-default yes connection.autoconnect yes connection.autoconnect-priority 10
  echo "   lights network: ${LAN_IP:-DHCP}"
fi

if [ "$AP" = 1 ]; then
  echo "== setup access point (WLED-style fallback)"
  name=$(cat /var/lib/ci-sensing/demo/hostname 2>/dev/null || hostname)
  [ -s /var/lib/ci-sensing/demo/ap.psk ] || (umask 077; py/bin/python -c 'import secrets; print("".join(secrets.choice("abcdefghjkmnpqrstuvwxyz23456789") for _ in range(10)), end="")' > /var/lib/ci-sensing/demo/ap.psk)
  chmod 600 /var/lib/ci-sensing/demo/ap.psk
  wif=$(nmcli -t -f DEVICE,TYPE device | awk -F: '$2=="wifi"{print $1; exit}')
  if [ -n "$wif" ]; then
    nmcli -t -f NAME connection show | grep -qx d2l-ap || nmcli connection add type wifi ifname "$wif" con-name d2l-ap ssid "$name-setup" >/dev/null
    nmcli connection modify d2l-ap 802-11-wireless.ssid "$name-setup" 802-11-wireless.mode ap 802-11-wireless.band bg 802-11-wireless.channel 6 \
      wifi-sec.key-mgmt wpa-psk wifi-sec.proto rsn wifi-sec.pairwise ccmp wifi-sec.group ccmp wifi-sec.psk "$(cat /var/lib/ci-sensing/demo/ap.psk)" \
      ipv4.method shared ipv4.addresses 192.168.4.1/24 ipv6.method disabled connection.autoconnect no
    # captive portal: the AP's DNS answers every name with the box, so phones open the settings page
    mkdir -p /etc/NetworkManager/dnsmasq-shared.d
    echo 'address=/#/192.168.4.1' > /etc/NetworkManager/dnsmasq-shared.d/d2l-captive.conf
    echo "   SSID $name-setup, password in /var/lib/ci-sensing/demo/ap.psk, page at http://192.168.4.1/"
  else
    echo "   no Wi-Fi device: no setup AP"
  fi
else
  nmcli connection delete d2l-ap >/dev/null 2>&1 || true
  rm -f /etc/systemd/system.control/d2l-wifi-fallback.service
fi

echo "== start"
systemctl daemon-reload
systemctl stop sbc-tdplayer.service td-camfeed.service 2>/dev/null || true
[ "$HWFIX" = 1 ] && systemctl restart d2l-hwfix.service && journalctl -u d2l-hwfix -n 6 -o cat --no-pager
systemctl restart d2l.target
sleep 3
systemctl --no-pager --plain list-units 'd2l*'
