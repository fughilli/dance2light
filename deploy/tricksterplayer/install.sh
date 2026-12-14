#!/usr/bin/env bash
# Install the searchlight pipeline on tricksterplayer so it starts at boot. Run as root on the box
# from the repo copy at /root/dance2light (rsync the repo there first). Safe to re-run.
#
#   Kinect v2 -> kinect_bridge (depth on the Vega, OpenCL) -> pose_service (CPU, DWPose-s)
#     -> hand_demo (--point-chord) -> searchlights.py -> OSC to Neal's lights
#   searchlight_preview.py: the 3D preview, camera/detector debug view and tuning, on port 80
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
cd "$R"

echo "== nix builds (GC roots under $R)"
nix-build --impure deploy/tricksterplayer/build.nix -A kinect-bridge -o kb
nix-build --impure deploy/tricksterplayer/build.nix -A python -o py
nix-build --impure deploy/tricksterplayer/build.nix -A mesa-opencl -o mesa-ocl

echo "== python venv"
[ -x venv/bin/python ] || py/bin/python -m venv --system-site-packages venv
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
  # uncalibrated defaults (Rob's mapping: +-90 deg yaw over raw 0..1, 0..90 deg elevation);
  # run searchlights.py --calibrate on site to fit heading / spans
  cat > /var/lib/ci-sensing/demo/searchlights.json <<'JSON'
{"lights": {"1": {"arm": "left"}, "2": {"arm": "right"}}}
JSON
fi

echo "== systemd units (/etc/systemd/system.control)"
U=/etc/systemd/system.control
mkdir -p $U/multi-user.target.wants
cp deploy/tricksterplayer/units/*.service deploy/tricksterplayer/units/*.target $U/
ln -sf ../d2l.target $U/multi-user.target.wants/d2l.target
for s in sbc-tdplayer.service td-camfeed.service; do ln -sf /dev/null $U/$s; done   # mask the trickster

echo "== network: wired to the lights' Linksys (DHCP, no default route, multicast out this port); Wi-Fi keeps the internet"
if nmcli -t -f NAME connection show | grep -qx d2l-lights; then
  nmcli connection modify d2l-lights ipv4.method auto ipv4.never-default yes ipv4.routes 224.0.0.0/4 ipv6.method auto ipv6.never-default yes connection.autoconnect yes connection.autoconnect-priority 10
else
  nmcli connection add type ethernet ifname eno1 con-name d2l-lights ipv4.method auto ipv4.never-default yes ipv4.routes 224.0.0.0/4 ipv6.method auto ipv6.never-default yes connection.autoconnect yes connection.autoconnect-priority 10
fi

echo "== start"
systemctl daemon-reload
systemctl stop sbc-tdplayer.service td-camfeed.service 2>/dev/null || true
systemctl restart d2l.target
sleep 3
systemctl --no-pager --plain list-units 'd2l*'
