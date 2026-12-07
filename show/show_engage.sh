#!/bin/sh
# Re-engage the tracking show: fixture output (hand-demo) and sound (fixture-music unit, now running
# show_music.py: piano trills, movement-driven sub drone, light strings, on pytheory in venv-music).
# Tracking (pose-service, kinect-bridge-A/B, lh-world) is left alone.
# Installed on the box as /var/lib/ci-sensing/show_engage.sh. Release: systemctl stop hand-demo fixture-music
systemctl reset-failed hand-demo fixture-music 2>/dev/null
systemctl is-active -q hand-demo || systemd-run --unit hand-demo --working-directory=/var/lib/ci-sensing/calib -p Restart=always /var/lib/ci-sensing/py hand_demo.py --fixture PixieLamp2 --fixture BigLamp --fixture FugWidget --fixture Cube --tracked PixieLamp2
systemctl is-active -q fixture-music || systemd-run --unit fixture-music --working-directory=/var/lib/ci-sensing/audio -p Restart=always -E LD_LIBRARY_PATH=/run/current-system/sw/share/nix-ld/lib /var/lib/ci-sensing/venv-music/bin/python sdwrap.py show_music.py --device 'JBL PartyBox'
