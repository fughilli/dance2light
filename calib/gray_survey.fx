// Gray-code survey only (survey_runner.py drives it: mode, scode, slevel; optionally a face range).
// Deploy it for a survey, then put the show effect back. Every LED with face_lo <= idx < face_hi
// shows (idx - face_lo) as the Splanc mapping pattern; the rest stay dark.
uniform float mode    : 0.0 .. 1.0 = 1.0;
uniform vec4  scode   : 0.0 .. 8192.0 = 1.0, 0.0, 1.0, 0.0;
uniform float slevel  : 0.0 .. 1.0 = 0.3;
uniform float face_lo : 0.0 .. 100000.0 = 0.0;
uniform float face_hi : 0.0 .. 100000.0 = 100000.0;

vec3 shade(Led led) {
  float i = float(led.idx);
  if (i < face_lo || i >= face_hi || scode.z > 1.5) {
    return vec3(0.0);
  }
  if (scode.z > 0.5) {
    return vec3(slevel);
  }
  float bit = step(0.5, fract((i - face_lo + scode.x) / (4.0 * scode.x)));
  return vec3(slevel * abs(bit - scode.y));
}
