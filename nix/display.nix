# TV preview on the RTX 4090's HDMI (a portrait TV): a bare Xorg on :0 (nvidia DDX; it
# drives the outputs itself, so the console's nomodeset / no nvidia-drm KMS can stay)
# running calib/preview.py fullscreen. No display manager, no desktop.
#
#   systemctl restart tv-preview        # after copying a new preview.py
#   ROTATE=right in the unit's env flips the picture if it comes out upside down
{ config, lib, pkgs, ... }:
let
  kiosk = pkgs.writeShellScript "tv-preview-session" ''
    export PATH=${lib.makeBinPath [ pkgs.xorg.xrandr pkgs.xorg.xset pkgs.xorg.xsetroot pkgs.coreutils pkgs.gnugrep pkgs.gawk ]}:$PATH
    xsetroot -solid black
    xset s off -dpms s noblank
    # rotate every connected output to portrait
    for o in $(xrandr --query | awk '/ connected/{print $1}'); do
      # 1080p60: the preview is drawn at 1080x1920, so no scaling (a 4K mode costs CPU)
      xrandr --output "$o" --mode 1920x1080 --rate 60 --rotate "''${ROTATE:-left}" \
        || xrandr --output "$o" --auto --rotate "''${ROTATE:-left}" || true
    done
    xrandr --query | head -5
    export QT_QPA_PLATFORM=xcb
    exec /var/lib/ci-sensing/py /var/lib/ci-sensing/calib/preview.py
  '';
in
{
  services.xserver = {
    enable = true;
    autorun = false;                      # nothing on display-manager.service
    displayManager.startx.enable = true;  # provides xinit + /etc/X11/xinit/xserverrc (nvidia config)
    display = null;                       # given by tv-preview below
    tty = null;
    excludePackages = [ pkgs.xterm ];
  };

  # xserver.enable would also turn on the desktop defaults (PipeWire, which takes over the
  # ALSA "default" device the demo's music plays to; speech-dispatcher; portals; fonts).
  services.graphical-desktop.enable = lib.mkForce false;
  services.pipewire.enable = lib.mkForce false;
  services.speechd.enable = lib.mkForce false;

  systemd.services.tv-preview = {
    description = "TV preview (Kinect colour + skeletons) on the HDMI output";
    wantedBy = [ "multi-user.target" ];
    after = [ "systemd-user-sessions.service" "kinect-bridge-A.service" ];
    environment = { ROTATE = "right"; HOME = "/root"; };
    serviceConfig = {
      ExecStart = "${pkgs.xorg.xinit}/bin/xinit ${kiosk} -- /etc/X11/xinit/xserverrc :0 vt7 -keeptty";
      Restart = "always";
      RestartSec = 3;
    };
  };
}
