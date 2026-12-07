#!/bin/sh
# Support units that are not (yet) in the Nix config. They are transient, so run this after a
# reboot or power loss, before show_engage.sh.
mkdir -p /run/demo
systemctl is-active -q lamp-console || systemd-run --unit lamp-console --working-directory=/var/lib/ci-sensing/calib -p Restart=always /var/lib/ci-sensing/py lamp_console.py 192.168.100.168 /var/lib/ci-sensing/out/pixielamp2_console.log PixieLamp2
systemctl is-active -q lh-world || systemd-run --unit lh-world --working-directory=/var/lib/ci-sensing/calib -p Restart=always /var/lib/ci-sensing/py lh_world.py --lamp 192.168.100.168 --calibration /var/lib/ci-sensing/lh_calibration_w3b.json --master /var/lib/ci-sensing/lh_calibration_w3b.master.json
