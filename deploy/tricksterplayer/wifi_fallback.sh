#!/usr/bin/env bash
# WLED-style setup access point. When the box can't join any known Wi-Fi for a minute, it brings up
# its own network (NetworkManager profile d2l-ap: "<hostname>-setup", WPA2, 192.168.4.1, DNS answering
# everything with 192.168.4.1 so phones pop up the settings page as a captive portal). Every 5 min
# with nobody connected it drops the AP for a moment to look for the known networks again.
# The radio can't be a client and an AP at once, so the box is off the tailnet while the AP is up.
set -u
export PATH=/run/current-system/sw/bin:$PATH
AP=d2l-ap
WAIT_DOWN=60          # s without a Wi-Fi connection before the AP comes up
RETRY=300             # s of an idle AP before looking for known networks again
IF=$(nmcli -t -f DEVICE,TYPE device | awk -F: '$2=="wifi"{print $1; exit}')
[ -n "$IF" ] || { echo "wifi_fallback: no Wi-Fi device"; exec sleep infinity; }
nmcli -t -f NAME connection show | grep -qx "$AP" || { echo "wifi_fallback: no $AP profile (run install.sh)"; exec sleep infinity; }

conn() { nmcli -t -f GENERAL.CONNECTION device show "$IF" 2>/dev/null | cut -d: -f2-; }
clients() { ip neigh show dev "$IF" 2>/dev/null | grep -cvE 'FAILED|INCOMPLETE'; }

down_since=0; ap_since=0
while true; do
  now=$(date +%s); c=$(conn)
  if [ -n "$c" ] && [ "$c" != "$AP" ]; then             # on a known network: nothing to do
    down_since=0; ap_since=0
  elif [ "$c" = "$AP" ]; then
    [ "$ap_since" = 0 ] && ap_since=$now
    if [ $((now - ap_since)) -ge $RETRY ] && [ "$(clients)" = 0 ]; then
      echo "wifi_fallback: AP idle for ${RETRY}s: looking for known networks"
      nmcli connection down "$AP" >/dev/null 2>&1
      nmcli device wifi rescan ifname "$IF" >/dev/null 2>&1
      sleep 25                                          # NetworkManager autoconnects if one is in range
      c=$(conn)
      if [ -n "$c" ] && [ "$c" != "$AP" ]; then
        echo "wifi_fallback: joined $c"; down_since=0; ap_since=0
      else
        echo "wifi_fallback: no known network: AP back up"
        nmcli connection up "$AP" >/dev/null 2>&1; ap_since=$(date +%s)
      fi
    fi
  else                                                  # not connected to anything
    [ "$down_since" = 0 ] && down_since=$now
    if [ $((now - down_since)) -ge $WAIT_DOWN ]; then
      echo "wifi_fallback: no Wi-Fi for ${WAIT_DOWN}s: starting the setup AP"
      nmcli connection up "$AP" >/dev/null 2>&1 && ap_since=$(date +%s) || echo "wifi_fallback: AP failed to start"
      down_since=0
    fi
  fi
  sleep 10
done
