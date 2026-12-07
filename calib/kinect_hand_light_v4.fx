// kinect-splanc: light from people's hands and the Vive stylus. Two slots, each in its own
// colour. v4: v3's per-frame culling in a form that fits the VM's 4 KiB bytecode cap.
//
// mode 1 (survey): every LED blinks its own index as a Gray code, one bit at a time,
//   each bit followed by its inverse (the Splanc mapping pattern).
// mode 0 (light): each slot as two packed mat4 uniforms over OSC
//   (udp/9000: /p1g ,f x16  /p1l ,f x16  /p2g  /p2l), positions in this map's frame:
//     pNg: (glow end a, glow on) (glow end b, present) (colour, 0) (unused)
//     pNl: (beam 1 origin, on) (beam 1 direction, 0) (beam 2 origin, on) (beam 2 direction, 0)
//   Nobody present: a slow idle breathing.
//
// Cost: update() culls every glow / beam that can't reach the fixture (the map lies within
// 0.15 map units of its origin) and precomputes everything per frame; shade() is fixed point over the
// survivors only, and returns the idle colour at once when nothing reaches the fixture.
// Size: the per-beam / per-glow code exists once (helpers + loops over state arrays);
// v3 pasted it four and two times and compiled to 4898 B, over the firmware's 4096 B cap
// (an oversized upload is dropped silently and the deploy hangs).
// v4 compiles to 3985 B (firmware 1.17.0 compiler). Keep it under 4096 B when editing:
// check bytecode_bytes with compile_effect before deploying.

uniform float mode    : 0.0 .. 1.0 = 0.0;           // 0 light, 1 survey
uniform mat4  p1g;
uniform mat4  p1l;
uniform mat4  p2g;
uniform mat4  p2l;
uniform float radius  : 0.0 .. 0.5 = 0.08;          // glow: full light inside (map units)
uniform float reach   : 0.01 .. 1.0 = 0.25;         // glow: falls to zero ~2x this past radius
uniform float gain    : 0.0 .. 4.0 = 1.0;
uniform float facing  : 0.0 .. 1.0 = 0.6;           // unused (kept for senders)
uniform vec3  core    : color = 1.0, 0.93, 0.8;     // unused (kept for senders)
uniform float lwidth  : 0.005 .. 0.2 = 0.025;       // beam radius at the apex
uniform float lgain   : 0.0 .. 4.0 = 1.5;
uniform float lcone   : 0.0 .. 1.0 = 0.2;           // beam widens by this per unit length
uniform vec3  idle    : color = 0.02, 0.03, 0.08;
uniform vec4  scode   : 0.0 .. 1024.0 = 1.0, 0.0, 1.0, 0.0;
uniform float slevel  : 0.0 .. 1.0 = 0.25;

state float on1;
state float on2;
state float pr1;
state float pr2;
state vec4  ln;
state vec3  idc;
state float any;
state fixed r2;
state fixed irch;
state fixed G[16];          // per glow (2): level, a.xyz, u.xyz, 1/|u|^2
state fixed B[32];          // per beam (4): level, o.xyz, d.xyz, 1/w^2 at the fixture
state fixed C[9];           // slot 1 rgb, slot 2 rgb, idle rgb

void prep_glow(int i, vec3 a, vec3 b, float g) {
  vec3 u = b - a;
  float uu = max(dot(u, u), 0.000001);
  float lim = 0.15 + sqrt(radius * radius + 4.0 * reach * reach);
  vec3 c = a + u * clamp(dot(-a, u) / uu, 0.0, 1.0);
  g = g * step(dot(c, c), lim * lim);
  any = max(any, step(0.003, g));
  int k = i * 8;
  G[k] = fixed(g);
  G[k + 1] = fixed(a.x); G[k + 2] = fixed(a.y); G[k + 3] = fixed(a.z);
  G[k + 4] = fixed(u.x); G[k + 5] = fixed(u.y); G[k + 6] = fixed(u.z);
  G[k + 7] = fixed(1.0 / uu);
}

void prep_beam(int i, vec3 o, vec3 d, float lv) {
  float tc = -dot(o, d);
  float w = lwidth + max(tc, 0.0) * lcone;
  float lim = w + 0.15 * (1.0 + lcone);
  float b = lv * lgain / (1.0 + tc * tc * 0.15);
  b = b * step(-0.15, tc) * step(max(dot(o, o) - tc * tc, 0.0), lim * lim);
  any = max(any, step(0.003, b));
  int k = i * 8;
  B[k] = fixed(b);
  B[k + 1] = fixed(o.x); B[k + 2] = fixed(o.y); B[k + 3] = fixed(o.z);
  B[k + 4] = fixed(d.x); B[k + 5] = fixed(d.y); B[k + 6] = fixed(d.z);
  B[k + 7] = fixed(1.0 / max(w * w, 0.00001));
}

void update() {
  float k = min(dt * 5.0, 1.0);
  float kl = min(dt * 12.0, 1.0);
  on1 = on1 + (p1g[0].w - on1) * k;
  on2 = on2 + (p2g[0].w - on2) * k;
  pr1 = pr1 + (p1g[1].w - pr1) * k;
  pr2 = pr2 + (p2g[1].w - pr2) * k;
  ln = ln + (vec4(p1l[0].w, p1l[2].w, p2l[0].w, p2l[2].w) - ln) * kl;
  r2 = fixed(radius * radius);
  irch = fixed(0.25 / max(reach * reach, 0.0001));
  any = 0.0;
  prep_glow(0, p1g[0].xyz, p1g[1].xyz, on1 * gain);
  prep_glow(1, p2g[0].xyz, p2g[1].xyz, on2 * gain);
  prep_beam(0, p1l[0].xyz, p1l[1].xyz, ln.x);
  prep_beam(1, p1l[2].xyz, p1l[3].xyz, ln.y);
  prep_beam(2, p2l[0].xyz, p2l[1].xyz, ln.z);
  prep_beam(3, p2l[2].xyz, p2l[3].xyz, ln.w);
  float br = (0.65 + 0.35 * (abs(fract(time * 0.175) * 2.0 - 1.0) * 2.0 - 1.0)) * (1.0 - max(pr1, pr2));
  idc = idle * br;
  C[0] = fixed(p1g[2].x); C[1] = fixed(p1g[2].y); C[2] = fixed(p1g[2].z);
  C[3] = fixed(p2g[2].x); C[4] = fixed(p2g[2].y); C[5] = fixed(p2g[2].z);
  C[6] = fixed(idc.x); C[7] = fixed(idc.y); C[8] = fixed(idc.z);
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
  if (any < 0.5) {
    return idc;
  }
  fixed px = fixed(led.pos.x);
  fixed py = fixed(led.pos.y);
  fixed pz = fixed(led.pos.z);
  fixed s[2];
  s[0] = 0.0fx;
  s[1] = 0.0fx;
  for (int i = 0; i < 2; i = i + 1) {
    int k = i * 8;
    if (G[k] > 0.003fx) {
      fixed vx = px - G[k + 1];
      fixed vy = py - G[k + 2];
      fixed vz = pz - G[k + 3];
      fixed h = clamp((vx * G[k + 4] + vy * G[k + 5] + vz * G[k + 6]) * G[k + 7], 0.0fx, 1.0fx);
      vx = vx - G[k + 4] * h;
      vy = vy - G[k + 5] * h;
      vz = vz - G[k + 6] * h;
      fixed f = max(1.0fx - max(vx * vx + vy * vy + vz * vz - r2, 0.0fx) * irch, 0.0fx);
      s[i] = f * f * G[k];
    }
  }
  for (int j = 0; j < 4; j = j + 1) {
    int k = j * 8;
    if (B[k] > 0.003fx) {
      fixed wx = px - B[k + 1];
      fixed wy = py - B[k + 2];
      fixed wz = pz - B[k + 3];
      fixed t = wx * B[k + 4] + wy * B[k + 5] + wz * B[k + 6];
      if (t > 0.0fx) {
        fixed x = (wx * wx + wy * wy + wz * wz - t * t) * B[k + 7];
        if (x < 1.0fx) {
          s[j / 2] = s[j / 2] + min(2.0fx - x * 2.0fx, 1.0fx) * B[k];
        }
      }
    }
  }
  fixed s1 = min(s[0], 1.5fx);
  fixed s2 = min(s[1], 1.5fx);
  if (s1 + s2 < 0.002fx) {
    return idc;
  }
  return vec3(float(C[0] * s1 + C[3] * s2 + C[6]), float(C[1] * s1 + C[4] * s2 + C[7]), float(C[2] * s1 + C[5] * s2 + C[8]));
}
