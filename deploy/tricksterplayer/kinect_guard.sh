#!/usr/bin/env bash
# Kinect v2 USB guard (tricksterplayer: Ryzen 5 3500U, AMD xHCI).
#
# The Kinect sometimes wedges its USB link: the kernel keeps re-enumerating it and every attempt
# fails ("can't read configurations, error -71"), and replugging or power-cycling the Kinect alone
# doesn't clear it. Unbinding and rebinding that port's xHCI controller does. This loop watches the
# kernel log for those errors and resets the controller they came from, at most once a minute.
# (The Kinect is the only device on its controller; a reset of another one blips e.g. Bluetooth.)
set -u
export PATH=/run/current-system/sw/bin:$PATH
last=0
while true; do
  sleep 5
  bus=$(journalctl -k -S -20s -o cat 2>/dev/null \
        | sed -n 's/.*usb \([0-9][0-9]*\)-[0-9.][0-9.]*: .*error -71.*/\1/p' | tail -1)
  [ -z "$bus" ] && continue
  now=$(date +%s)
  [ $((now - last)) -lt 60 ] && continue
  pci=$(basename "$(readlink -f /sys/bus/usb/devices/usb$bus/..)")
  [ -e "/sys/bus/pci/drivers/xhci_hcd/$pci" ] || { echo "kinect_guard: usb$bus: no xhci controller found"; continue; }
  echo "kinect_guard: USB errors (-71) on bus $bus: resetting xHCI controller $pci"
  echo "$pci" > /sys/bus/pci/drivers/xhci_hcd/unbind
  sleep 3
  echo "$pci" > /sys/bus/pci/drivers/xhci_hcd/bind
  last=$(date +%s)
done
