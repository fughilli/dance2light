// kinect-splanc: light from people's hands and the Vive stylus, placed by a Kinect survey or
// the lamp's own tracker. Three slots (a person or the stylus), each in its own colour; every
// slot has a glow and two flashlight cones; overlaps blend their hues (hue()).
//
// Surveys use gray_survey.fx (deployed for the survey only), to keep this one under 4 KiB.
// A touch between two people sends `pulse`: a shell that expands from the contact point.
// A cone with a negative radius is a plane slice: the LEDs within |radius| of the plane through its
// apex with its direction as normal (a room-fixed virtual plane, for a held tracked lamp).
// mode 0 (light): per slot N two packed mat4 uniforms over OSC (udp/9000, one per datagram),
//   positions in this map's frame:
//     pNg: (glow end a, glow level) (glow end b, present) (colour; arm 2 gets colour.zxy) (unused)
//     pNl: (cone 1 apex, level) (cone 1 direction, cone radius at this fixture) (cone 2 ...)
//   The sender (hand_demo.py) smooths the levels, folds distance fading into them, and sends
//   level 0 for anything that can't reach this fixture, so that costs one compare per LED.
//
// Size: the per-glow / per-cone code exists once (helpers + loops over state arrays) to stay
// under the firmware's 4096 B bytecode cap; an oversized upload is dropped silently and the
// deploy hangs the player until a power cycle. Check bytecode_bytes before deploying edits.
// No `fx` literals: firmware 1.17.0's own compiler doesn't know them (constants live in K).

uniform mat4  p1g;
uniform mat4  p1l;
uniform mat4  p2g;
uniform mat4  p2l;
uniform mat4  p3g;
uniform mat4  p3l;
uniform float radius  : 0.0 .. 0.5 = 0.08;          // glow: full light inside (map units)
uniform float reach   : 0.01 .. 1.0 = 0.25;         // glow: falls to zero ~2x this past radius
uniform float gain    : 0.0 .. 4.0 = 1.0;
uniform float lwidth  : 0.005 .. 0.2 = 0.025;       // minimum cone radius
uniform float lgain   : 0.0 .. 4.0 = 1.5;
uniform vec3  idle    : color = 0.02, 0.03, 0.08;
uniform vec4  pulse   : -100.0 .. 100.0 = 0.0, 0.0, 0.0, 0.0;   // touch pulse: centre (map), radius
uniform vec4  pulsec  : 0.0 .. 4.0 = 0.0, 0.0, 0.0, 0.0;         // its colour, level (0 = none)
uniform float pulsew  : 0.001 .. 1.0 = 0.05;                     // half-thickness of the shell

state float pr;
state float any;
state vec3  idc;
state fixed K[5];           // 0, 1, 2, 1.5, 0.003
state fixed Q[2];           // radius^2, 1/(4 reach^2)
state fixed G[24];          // per glow (3): level, a.xyz, u.xyz, 1/|u|^2
state fixed B[48];          // per cone (6): level, o.xyz, d.xyz, 1/w^2 at the fixture
state int AG[3];            // active glows (offsets into G), this frame
state int AB[6];            // active cones (offsets into B)
state int nG;
state int nB;
state vec3 C[6];            // per slot: arm 1 (and glow) colour, arm 2 colour

void prep_glow(int i, vec3 a, vec3 b, float g) {
  vec3 u = b - a;
  int k = i * 8;
  G[k] = fixed(g * gain);
  G[k + 1] = fixed(a.x); G[k + 2] = fixed(a.y); G[k + 3] = fixed(a.z);
  G[k + 4] = fixed(u.x); G[k + 5] = fixed(u.y); G[k + 6] = fixed(u.z);
  G[k + 7] = fixed(1.0 / max(dot(u, u), 0.000001));
  any = max(any, g);
}

void prep_cone(int i, vec4 o, vec4 d) {
  float w = max(abs(d.w), lwidth);
  int k = i * 8;
  B[k] = fixed(o.w * lgain);
  B[k + 1] = fixed(o.x); B[k + 2] = fixed(o.y); B[k + 3] = fixed(o.z);
  B[k + 4] = fixed(d.x); B[k + 5] = fixed(d.y); B[k + 6] = fixed(d.z);
  B[k + 7] = fixed((step(0.0, d.w) * 2.0 - 1.0) / max(w * w, 0.00001));
  any = max(any, o.w);
}

void arms(int i, vec4 c) {         // arm 1 (and glow): the slot colour; arm 2: its channels rotated
  C[i * 2] = c.xyz;
  C[i * 2 + 1] = c.zxy;
}

void update() {
  K[0] = fixed(0.0); K[1] = fixed(1.0); K[2] = fixed(2.0); K[4] = fixed(0.003);
  pr = pr + (max(max(p1g[1].w, p2g[1].w), p3g[1].w) - pr) * min(dt * 5.0, 1.0);
  Q[0] = fixed(radius * radius);
  Q[1] = fixed(0.25 / max(reach * reach, 0.0001));
  any = 0.0;
  prep_glow(0, p1g[0].xyz, p1g[1].xyz, p1g[0].w);
  prep_glow(1, p2g[0].xyz, p2g[1].xyz, p2g[0].w);
  prep_glow(2, p3g[0].xyz, p3g[1].xyz, p3g[0].w);
  prep_cone(0, p1l[0], p1l[1]);
  prep_cone(1, p1l[2], p1l[3]);
  prep_cone(2, p2l[0], p2l[1]);
  prep_cone(3, p2l[2], p2l[3]);
  prep_cone(4, p3l[0], p3l[1]);
  prep_cone(5, p3l[2], p3l[3]);
  nG = 0;
  for (int i = 0; i < 3; i = i + 1) {
    if (G[i * 8] > K[4]) {
      AG[nG] = i * 8;
      nG = nG + 1;
    }
  }
  nB = 0;
  for (int j = 0; j < 6; j = j + 1) {
    if (B[j * 8] > K[4]) {
      AB[nB] = j * 8;
      nB = nB + 1;
    }
  }
  float br = (0.65 + 0.35 * sin(time * 1.1)) * (1.0 - pr);
  idc = idle * br;
  arms(0, p1g[2]);
  arms(1, p2g[2]);
  arms(2, p3g[2]);
}

// Hue blending: overlapping lights mix their hues instead of adding up per channel and clipping
// (which washes towards white). Most of the common grey is taken out, and the result is scaled so
// its largest channel is the brightest light (capped at 1): a hue-preserving tone map.
vec3 hue(vec3 m) {
  float mx = max(max(m.x, m.y), m.z);
  float mn = min(min(m.x, m.y), m.z) * 0.85;
  return (m - mn) * (min(mx, 1.0) / max(mx - mn, 0.001));
}

vec3 shade(Led led) {
  float e = 1.0 - abs(length(led.pos - pulse.xyz) - pulse.w) / pulsew;   // a touch: an expanding shell
  vec3 pc = pulsec.xyz * (max(e, 0.0) * e * pulsec.w);
  if (any < 0.003) {
    return idc + hue(pc);
  }
  fixed px = fixed(led.pos.x);
  fixed py = fixed(led.pos.y);
  fixed pz = fixed(led.pos.z);
  fixed s[6];                       // per slot: glow + arm 1 cone, arm 2 cone
  for (int j = 0; j < 6; j = j + 1) {
    s[j] = K[0];
  }
  for (int n = 0; n < nG; n = n + 1) {
    int k = AG[n];
    if (k >= 0) {
      fixed vx = px - G[k + 1];
      fixed vy = py - G[k + 2];
      fixed vz = pz - G[k + 3];
      fixed h = clamp((vx * G[k + 4] + vy * G[k + 5] + vz * G[k + 6]) * G[k + 7], K[0], K[1]);
      vx = vx - G[k + 4] * h;
      vy = vy - G[k + 5] * h;
      vz = vz - G[k + 6] * h;
      fixed f = max(K[1] - max(vx * vx + vy * vy + vz * vz - Q[0], K[0]) * Q[1], K[0]);
      s[k / 4] = f * f * G[k];
    }
  }
  for (int n = 0; n < nB; n = n + 1) {
    int k = AB[n];
    if (k >= 0) {
      fixed wx = px - B[k + 1];
      fixed wy = py - B[k + 2];
      fixed wz = pz - B[k + 3];
      fixed t = wx * B[k + 4] + wy * B[k + 5] + wz * B[k + 6];
      fixed x = t * t * B[k + 7];
      if (B[k + 7] > K[0]) {
        x = (wx * wx + wy * wy + wz * wz) * B[k + 7] - x;
        if (t < K[0]) {
          x = K[1];
        }
      } else {
        x = K[0] - x;
      }
      if (x < K[1]) {
        s[k / 8] = s[k / 8] + min(K[2] - x * K[2], K[1]) * B[k];
      }
    }
  }
  vec3 m = pc;
  for (int j = 0; j < 6; j = j + 1) {
    m = m + C[j] * float(s[j]);
  }
  return idc + hue(m);
}
