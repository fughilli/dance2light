{
  # Contact Improv Sensing — the RTX 4090 sensing box (fugstudio-renderbox).
  #
  # Built with sbc-deploy's mkSbcProject (x86_64 family). The box runs capture
  # (libfreenect2 bridge per Kinect), GPU pose, fusion and the OSC feature bus;
  # TouchDesigner and Ableton stay on the Mac. See the launch design doc.
  #
  # Deploy: ./deploy.sh (evaluates here, builds and switches on the box).
  description = "Contact Improv Sensing — sensing box";

  inputs = {
    # Local sbc-deploy checkout (carries the x86 firmware + Wi-Fi power-save
    # fixes that are not pushed yet).
    sbc-deploy.url = "path:/Users/kevin/Projects/git_checkouts/sbc-deploy/nix";
  };

  outputs = { self, sbc-deploy, ... }:
    sbc-deploy.lib.mkSbcProject {
      hostName = "fugstudio-renderbox";
      family = "x86_64";
      systemModules = [ ./nix/box.nix ];
      appModules = [ ./nix/sensing.nix ./nix/display.nix ];
    };
}
