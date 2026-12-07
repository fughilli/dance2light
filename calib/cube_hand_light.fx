// kinect-splanc hand light for the cube (pool version): light from any number of people and
// styluses. Per-person slots (2 x mat4 each) cap a player at 3 people: the VM allows 128 uniform
// values and 128 state values. Here the sender (hand_demo.py) fills a shared POOL instead, the
// strongest elements first, every frame, whoever they belong to:
//   g1, g2: two glows each:   (a.xyz, level) (b.xyz, colour)  (a.xyz, level) (b.xyz, colour)
//   c1..c3: two cones each:   (apex.xyz, level + 16 * colour) (dir.xyz, radius)  x 2
//   pa: the palette, 4 colours (column i = colour i, rgb)
//   pulse, pulsec, pulsew: a touch between two people, a shell expanding from the contact point
// colour = a palette index 0..3. So 4 glows and 6 beams superpose at once. Surveys: gray_survey.fx.

uniform mat4  g1;
uniform mat4  g2;
uniform mat4  c1;
uniform mat4  c2;
uniform mat4  c3;
uniform mat4  pa;
uniform float radius  : 0.0 .. 0.5 = 0.08;
uniform float reach   : 0.01 .. 1.0 = 0.25;
uniform float gain    : 0.0 .. 4.0 = 1.0;
uniform float lwidth  : 0.005 .. 0.2 = 0.025;
uniform float lgain   : 0.0 .. 4.0 = 1.5;
uniform vec3  idle    : color = 0.02, 0.03, 0.08;
uniform vec4  pulse   : -100.0 .. 100.0 = 0.0, 0.0, 0.0, 0.0;   // touch pulse: centre (map), radius
uniform vec4  pulsec  : 0.0 .. 4.0 = 0.0, 0.0, 0.0, 0.0;         // its colour, level
uniform float pulsew  : 0.001 .. 1.0 = 0.05;
uniform float trail   : 0.0 .. 2.0 = 0.0;          // beam persistence (s): fast waving leaves a fading trail

state float any;
state vec3  idc;
state fixed K[6];           // 0, 1, 2, 1.5, 0.003, 0.002
state fixed Q[2];           // radius^2, 1/(4 reach^2)
state fixed G[32];          // per glow (4): level, a.xyz, u.xyz, 1/|u|^2
state fixed B[48];          // per cone (6): level, o.xyz, d.xyz, 1/w^2
state fixed PAL[12];        // the palette, 4 x rgb
state int AG[4];            // active glows: index + 16 * colour
state int AB[6];            // active cones: index + 16 * colour
state int nG;
state int nB;
state float TD;             // exp(-dt / trail): this frame's trail decay (0 = none)
buffer vec3 tr : fixed16;   // per LED: the beams' fading trail

void glow(int i, vec4 a, vec4 b) {
  vec3 u = b.xyz - a.xyz;
  int k = i * 8;
  G[k] = fixed(a.w * gain);
  G[k + 1] = fixed(a.x); G[k + 2] = fixed(a.y); G[k + 3] = fixed(a.z);
  G[k + 4] = fixed(u.x); G[k + 5] = fixed(u.y); G[k + 6] = fixed(u.z);
  G[k + 7] = fixed(1.0 / max(dot(u, u), 0.000001));
  if (a.w > 0.003) {
    AG[nG] = i + 16 * int(b.w);
    nG = nG + 1;
  }
  any = max(any, a.w);
}

void cone(int i, vec4 o, vec4 d) {
  float code = floor(o.w / 16.0);
  float lv = o.w - code * 16.0;
  float w = max(d.w, lwidth);
  int k = i * 8;
  B[k] = fixed(lv * lgain);
  B[k + 1] = fixed(o.x); B[k + 2] = fixed(o.y); B[k + 3] = fixed(o.z);
  B[k + 4] = fixed(d.x); B[k + 5] = fixed(d.y); B[k + 6] = fixed(d.z);
  B[k + 7] = fixed(1.0 / max(w * w, 0.00001));
  if (lv > 0.003) {
    AB[nB] = i + 16 * int(code);
    nB = nB + 1;
  }
  any = max(any, lv);
}

void colour(int i, vec4 c) {
  PAL[i * 3] = fixed(c.x); PAL[i * 3 + 1] = fixed(c.y); PAL[i * 3 + 2] = fixed(c.z);
}

void update() {
  K[0] = fixed(0.0); K[1] = fixed(1.0); K[2] = fixed(2.0); K[3] = fixed(1.5); K[4] = fixed(0.003); K[5] = fixed(0.002);
  Q[0] = fixed(radius * radius);
  Q[1] = fixed(0.25 / max(reach * reach, 0.0001));
  any = 0.0;
  nG = 0;
  nB = 0;
  glow(0, g1[0], g1[1]); glow(1, g1[2], g1[3]);
  glow(2, g2[0], g2[1]); glow(3, g2[2], g2[3]);
  cone(0, c1[0], c1[1]); cone(1, c1[2], c1[3]);
  cone(2, c2[0], c2[1]); cone(3, c2[2], c2[3]);
  cone(4, c3[0], c3[1]); cone(5, c3[2], c3[3]);
  colour(0, pa[0]); colour(1, pa[1]); colour(2, pa[2]); colour(3, pa[3]);
  idc = idle * (0.65 + 0.35 * sin(time * 1.1)) * (1.0 - clamp(any, 0.0, 1.0));
  TD = step(0.01, trail) * exp(-dt / max(trail, 0.01));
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
  vec3 pc = vec3(0.0);
  if (pulsec.w > 0.003) {                                                 // a touch: an expanding shell
    float e = 1.0 - abs(length(led.pos - pulse.xyz) - pulse.w) / pulsew;
    pc = pulsec.xyz * (max(e, 0.0) * e * pulsec.w);
  }
  if (any < 0.003) {
    if (TD > 0.0) {                                                     // nothing lit: just the fading trail
      vec3 tz = tr[led.idx] * TD;
      tr[led.idx] = tz;
      return idc + hue(pc + tz);
    }
    return idc + hue(pc);
  }
  fixed px = fixed(led.pos.x);
  fixed py = fixed(led.pos.y);
  fixed pz = fixed(led.pos.z);
  fixed r = K[0];
  fixed g = K[0];
  fixed b = K[0];
  fixed rb = K[0];                                                      // the beams, apart: they leave the trail
  fixed gb = K[0];
  fixed bb = K[0];
  for (int n = 0; n < nG; n = n + 1) {
    int k = (AG[n] % 16) * 8;
    int c = (AG[n] / 16) * 3;
    fixed vx = px - G[k + 1];
    fixed vy = py - G[k + 2];
    fixed vz = pz - G[k + 3];
    fixed h = clamp((vx * G[k + 4] + vy * G[k + 5] + vz * G[k + 6]) * G[k + 7], K[0], K[1]);
    vx = vx - G[k + 4] * h;
    vy = vy - G[k + 5] * h;
    vz = vz - G[k + 6] * h;
    fixed f = max(K[1] - max(vx * vx + vy * vy + vz * vz - Q[0], K[0]) * Q[1], K[0]);
    fixed v = min(f * f * G[k], K[3]);
    r = r + PAL[c] * v; g = g + PAL[c + 1] * v; b = b + PAL[c + 2] * v;
  }
  for (int n = 0; n < nB; n = n + 1) {
    int k = (AB[n] % 16) * 8;
    int c = (AB[n] / 16) * 3;
    fixed wx = px - B[k + 1];
    fixed wy = py - B[k + 2];
    fixed wz = pz - B[k + 3];
    fixed t = wx * B[k + 4] + wy * B[k + 5] + wz * B[k + 6];
    if (t > K[0]) {
      fixed x = (wx * wx + wy * wy + wz * wz - t * t) * B[k + 7];
      if (x < K[1]) {
        fixed v = min(min(K[2] - x * K[2], K[1]) * B[k], K[3]);
        rb = rb + PAL[c] * v; gb = gb + PAL[c + 1] * v; bb = bb + PAL[c + 2] * v;
      }
    }
  }
  vec3 tn = max(tr[led.idx] * TD, vec3(float(rb), float(gb), float(bb)));   // beams now, or their fading trail
  tr[led.idx] = tn;
  return idc + hue(pc + tn + vec3(float(r), float(g), float(b)));
}
