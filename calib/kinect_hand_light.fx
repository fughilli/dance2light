// kinect-splanc: light from people's hands and the Vive stylus, placed by a Kinect survey or
// the lamp's own tracker. Three slots (a person or the stylus), each in its own colour; every
// slot has a glow and two flashlight cones, and all of them superpose.
//
// mode 1 (survey): every LED blinks its own index as a Gray code (the Splanc mapping pattern).
// mode 0 (light): per slot N two packed mat4 uniforms over OSC (udp/9000, one per datagram),
//   positions in this map's frame:
//     pNg: (glow end a, glow level) (glow end b, present) (colour, 0) (unused)
//     pNl: (cone 1 apex, level) (cone 1 direction, cone radius at this fixture) (cone 2 ...)
//          A negative radius makes that "cone" a plane slice instead: the LEDs within |radius|
//          of the plane through the apex with the direction as its normal (a virtual plane
//          in the room, sent by hand_demo while a tracked lamp passes through it).
//   The sender (hand_demo.py) smooths the levels, folds distance fading into them, and sends
//   level 0 for anything that can't reach this fixture, so that costs one compare per LED.
//
// Size: the per-glow / per-cone code exists once (helpers + loops over state arrays) to stay
// under the firmware's 4096 B bytecode cap; an oversized upload is dropped silently and the
// deploy hangs the player until a power cycle. Check bytecode_bytes before deploying edits.
// No `fx` literals: firmware 1.17.0's own compiler doesn't know them (constants live in K).

uniform float mode    : 0.0 .. 1.0 = 0.0;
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
uniform vec4  scode   : 0.0 .. 1024.0 = 1.0, 0.0, 1.0, 0.0;
uniform float slevel  : 0.0 .. 1.0 = 0.25;

state float pr;
state float any;
state vec3  idc;
state fixed K[6];           // 0, 1, 2, 1.5, 0.003, 0.002
state fixed Q[2];           // radius^2, 1/(4 reach^2)
state fixed G[24];          // per glow (3): level, a.xyz, u.xyz, 1/|u|^2
state fixed B[48];          // per cone (6): level, o.xyz, d.xyz, 1/w^2 at the fixture
state int AG[3];            // active glows (offsets into G), this frame
state int AB[6];            // active cones (offsets into B)
state int nG;
state int nB;
state fixed C[12];          // slot rgb x3, idle rgb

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

void update() {
  K[0] = fixed(0.0); K[1] = fixed(1.0); K[2] = fixed(2.0); K[3] = fixed(1.5); K[4] = fixed(0.003); K[5] = fixed(0.002);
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
  C[0] = fixed(p1g[2].x); C[1] = fixed(p1g[2].y); C[2] = fixed(p1g[2].z);
  C[3] = fixed(p2g[2].x); C[4] = fixed(p2g[2].y); C[5] = fixed(p2g[2].z);
  C[6] = fixed(p3g[2].x); C[7] = fixed(p3g[2].y); C[8] = fixed(p3g[2].z);
  C[9] = fixed(idc.x); C[10] = fixed(idc.y); C[11] = fixed(idc.z);
}

vec3 shade(Led led) {
  if (mode > 0.5) {
    if (scode.z > 1.5) {
      return vec3(0.0);
    }
    if (scode.z > 0.5) {
      return vec3(slevel);
    }
    float bit = step(0.5, fract((float(led.idx) + scode.x) / (4.0 * scode.x)));
    return vec3(slevel * abs(bit - scode.y));
  }
  if (any < 0.003) {
    return idc;
  }
  fixed px = fixed(led.pos.x);
  fixed py = fixed(led.pos.y);
  fixed pz = fixed(led.pos.z);
  fixed s[3];
  s[0] = K[0];
  s[1] = K[0];
  s[2] = K[0];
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
      s[k / 8] = f * f * G[k];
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
        s[k / 16] = s[k / 16] + min(K[2] - x * K[2], K[1]) * B[k];
      }
    }
  }
  fixed s1 = min(s[0], K[3]);
  fixed s2 = min(s[1], K[3]);
  fixed s3 = min(s[2], K[3]);
  if (s1 + s2 + s3 < K[5]) {
    return idc;
  }
  return vec3(float(C[0] * s1 + C[3] * s2 + C[6] * s3 + C[9]), float(C[1] * s1 + C[4] * s2 + C[7] * s3 + C[10]), float(C[2] * s1 + C[5] * s2 + C[8] * s3 + C[11]));
}
