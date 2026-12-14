#!/bin/sh
# Searchlights (Project Flashlight, github.com/robgaunt/flashlight) from pointing: hand_demo.py
# streams every pointing arm (udp 9107) and searchlights.py turns them into the lights' OSC
# (224.0.0.1:8888). Arguments go to searchlights.py, e.g.
#   searchlights_engage.sh --lights 1,2 --mcast-if 192.168.1.10
# Run show_engage.sh first if the lamps and music should run too: if hand-demo isn't running,
# this starts it with no fixtures (tracking only). Release: systemctl stop searchlights
# Installed on the box as /var/lib/ci-sensing/searchlights_engage.sh.
systemctl reset-failed hand-demo searchlights 2>/dev/null
systemctl is-active -q hand-demo || systemd-run --unit hand-demo --working-directory=/var/lib/ci-sensing/calib -p Restart=always /var/lib/ci-sensing/py hand_demo.py
systemctl is-active -q searchlights || systemd-run --unit searchlights --working-directory=/var/lib/ci-sensing/calib -p Restart=always /var/lib/ci-sensing/py searchlights.py "$@"
