// Motor de luz da teia, em WebGL2: neurônios, ligações, pulsos, poeira, piso e brilho (bloom).
// A posição está em pixels do palco. Com yaw e pitch iguais a zero, o desenho é plano.
import { signed, waveData } from "./charts.js";

const SEG = 24, LEVELS = 5, DUST = 260;
const COMMON = `#version 300 es
precision highp float; precision highp sampler2D; precision highp sampler2DArray;
uniform vec2 uSize; uniform vec3 uView; uniform vec4 uCam; uniform float uDist, uTime;
const vec3 BLUE = vec3(.12, .46, 1.), RED = vec3(1., .16, .22), ORANGE = vec3(1., .42, .07), GRAY = vec3(.36, .42, .52);
vec3 hue(float v) { return v >= 0. ? BLUE : RED; }
vec3 ramp(float v) { float a = min(1., abs(v)); return vec3(.022, .03, .05) + hue(v) * pow(a, 1.25) * 1.5 + vec3(.75, .85, 1.) * smoothstep(.6, 1.1, a) * .7; }
`;
const PROJECT = `
vec3 project(vec3 p) { // x e y na tela; z é a escala da perspectiva
  p -= vec3(uSize * .5, 0.);
  float x = p.x * uCam.x + p.z * uCam.y, z = -p.x * uCam.y + p.z * uCam.x;
  float y = p.y * uCam.z + z * uCam.w; z = -p.y * uCam.w + z * uCam.z;
  float s = uDist / max(uDist * .16, uDist - z);
  return vec3((uSize * .5 + vec2(x, y) * s) * uView.z + uView.xy, s * uView.z);
}
vec4 clip(vec2 q) { return vec4(q.x / uSize.x * 2. - 1., 1. - q.y / uSize.y * 2., 0., 1.); }
`;
const NODE_V = `${COMMON}${PROJECT}
layout(location=0) in vec4 aPos; layout(location=1) in vec4 aVal; // valor antes, valor agora, aceso antes, aceso agora
uniform float uK, uSel, uTurn, uFlash; uniform bool uTile;
uniform float uScale; out vec2 vQ; out float vV, vOn, vPx; flat out int vI; flat out float vWide;
void main() {
  vec2 q = vec2(gl_VertexID & 1, gl_VertexID >> 1) * 2. - 1.;
  float pad = uTile ? 1.5 : 3.;
  vV = mix(aVal.x, aVal.y, uK); vOn = mix(aVal.z, aVal.w, uSel); vI = gl_InstanceID; vQ = q * pad;
  vWide = aPos.w * 2. * project(aPos.xyz).z * uScale; // lado da placa, em pixels reais
  float r = aPos.w * (1. + .22 * uFlash * abs(vV));
  if (uTile) { // o mapa vira de frente para o lado da camada
    vec3 p = project(aPos.xyz + vec3(cos(uTurn), 0., sin(uTurn)) * vQ.x * r + vec3(0., vQ.y * r, 0.));
    vPx = r * p.z; gl_Position = clip(p.xy);
  } else {
    vec3 p = project(aPos.xyz);
    vPx = max(.7, r * p.z); gl_Position = clip(p.xy + vQ * vPx);
  }
}`;
const NODE_F = `${COMMON}
in vec2 vQ; in float vV, vOn, vPx; flat in int vI; flat in float vWide; out vec4 o;
uniform bool uTile; uniform float uFlash; uniform vec3 uFlashColor; uniform sampler2DArray uMaps;
uniform sampler2D uWave; uniform vec3 uTrace; // canais por placa, pontos e meia largura do traço
float trace(vec2 u) { // ondas da placa, de -1 a 1: a altura e a cor são o valor
  float rows = uTrace.x, count = uTrace.y, best = 1e3, value = 0., px = max(fwidth(u.x), fwidth(u.y));
  bool many = rows > 1.;
  float x0 = many ? 70. / 512. : 7. / 96., x1 = many ? 498. / 512. : 89. / 96., row = many ? (488. / 512.) / rows : 1., amp = many ? row * .62 : 40.5 / 96.;
  // De longe, cada ponto é a média de vizinhos: uma linha lisa em vez de riscos menores que um pixel.
  int from = 0;
  for (int l = 0; l < 4 && count > 8. && (x1 - x0) / (count - 1.) * vWide * .6 < 3.2; l++) { from += int(count); count = ceil(count / 2.); }
  float last = count - 1., dx = (x1 - x0) / last; int at = int(floor((clamp(u.x, x0, x1) - x0) / dx)), near = many ? int(floor((u.y - 12. / 512.) / row)) : 0;
  for (int r = many ? near - 1 : 0; r <= (many ? near + 1 : 0); r++) {
    if (r < 0 || float(r) >= rows) continue;
    float mid = many ? 12. / 512. + (float(r) + .5) * row : .5; int line = many ? r : vI;
    for (int i = max(0, at - 2); i <= min(int(last) - 1, at + 2); i++) {
      float v0 = texelFetch(uWave, ivec2(from + i, line), 0).r, v1 = texelFetch(uWave, ivec2(from + i + 1, line), 0).r;
      vec2 a = vec2(x0 + float(i) * dx, mid - v0 * amp), ab = vec2(dx, (v0 - v1) * amp), p = u - a;
      float t = clamp(dot(p, ab) / dot(ab, ab), 0., 1.), d = length(p - ab * t);
      if (d < best) { best = d; value = mix(v0, v1, t); }
    }
  }
  float wide = max(uTrace.z, px * .7);
  return (.68 + .32 * abs(value)) * (value < 0. ? -1. : 1.) * (1. - smoothstep(wide - px * .5, wide + px * .5, best));
}
float cells(vec2 u) { // de perto, células com borda nítida; de longe, a média delas
  vec2 size = vec2(textureSize(uMaps, 0).xy), dx = dFdx(u), dy = dFdy(u), t = u * size, f = max(fwidth(t), 1e-4), i = floor(t + .5);
  t = i + clamp((t - i) / f, -.5, .5);
  return textureGrad(uMaps, vec3(mix(t / size, u, step(1., max(f.x, f.y))), float(vI)), dx * .6, dy * .6).r;
}
void main() {
  float a = min(1., abs(vV)), dim = mix(.07, 1., vOn), px = 1.3 / vPx;
  vec3 glow = hue(vV) * (.02 + .5 * a * a) + uFlashColor * uFlash * (.06 + .4 * a);
  if (uTile) {
    vec2 e = abs(vQ) - .86; float d = length(max(e, 0.)) + min(max(e.x, e.y), 0.) - .14;
    float body = 1. - smoothstep(-px, px, d);
    vec3 c = ramp(uTrace.x > 0. ? trace(vQ * .5 + .5) : cells(vQ * .5 + .5)) * .92;
    c += (hue(vV) * (.12 + .5 * a) + uFlashColor * uFlash * .6) * smoothstep(-.09, 0., d);
    float halo = exp(-max(d, 0.) * 6.) * (1. - smoothstep(.3, .5, d)) * (1. - body);
    o = vec4((c * body + glow * halo * .35) * dim, body * .94 * mix(.35, 1., vOn));
    return;
  }
  float d = length(vQ), body = 1. - smoothstep(1. - px, 1. + px, d);
  vec3 n = vec3(vQ, sqrt(max(0., 1. - d * d)));
  float light = .35 + .65 * max(0., dot(n, vec3(-.36, -.55, .75))), rim = pow(1. - n.z, 2.5);
  vec3 c = ramp(vV) * light + hue(vV) * rim * (.12 + .7 * a) + GRAY * rim * .22;
  c += vec3(.9, .95, 1.) * pow(max(0., dot(n, normalize(vec3(-.3, -.5, .9)))), 40.) * (.12 + .5 * a);
  c += uFlashColor * uFlash * (.05 + .5 * a);
  float halo = .4 * exp(-max(d - 1., 0.) * 2.8) * (1. - smoothstep(1.8, 3., d)) * (1. - body);
  o = vec4((c * body + glow * halo) * dim, body * mix(.25, 1., vOn)); // apagado fica transparente
}`;
const LINK_V = `${COMMON}${PROJECT}
layout(location=0) in vec3 aA; layout(location=1) in vec3 aB; layout(location=2) in vec2 aVal; // valor, semente
uniform float uCurve, uDip, uWide, uBand;
out float vT, vSide, vF, vSeed, vSoft; flat out float vV;
vec3 at(float t) {
  vec3 d = aB - aA, c0 = aA + mix(d / 3., vec3(d.x * .5, 0., 0.), uCurve), c1 = aB - mix(d / 3., vec3(d.x * .5, 0., 0.), uCurve);
  c0.y += uDip; c1.y += uDip;
  float g = 1. - t;
  return g*g*g*aA + 3.*g*g*t*c0 + 3.*g*t*t*c1 + t*t*t*aB;
}
void main() {
  float t = float(gl_VertexID >> 1) / ${SEG}., side = float(gl_VertexID & 1) * 2. - 1.;
  vec3 p = project(at(t)); vec2 dir = project(at(min(1., t + .02))).xy - project(at(max(0., t - .02))).xy;
  vec2 n = normalize(vec2(-dir.y, dir.x) + 1e-5);
  vV = aVal.x; vF = min(1., abs(vV)); vT = t; vSide = side; vSeed = aVal.y;
  float w = uBand > 0. ? uBand * p.z : max(2.2, (1.6 + 4.6 * vF) * uWide * sqrt(p.z));
  vSoft = w; gl_Position = clip(p.xy + n * side * w);
}`;
const LINK_F = `${COMMON}
in float vT, vSide, vF, vSeed, vSoft; flat in float vV; out vec4 o;
uniform float uBase, uD0, uD1, uPos, uDir, uAmb, uGrow, uFrom, uBand; uniform bool uNeutral; uniform vec3 uWaveColor;
void main() {
  float grown = 1. - smoothstep(uGrow - .12, uGrow, uFrom > .5 ? 1. - vT : vT);
  if (uBand > 0.) { o = vec4(GRAY * .10 * (1. - vSide * vSide) * uBase * grown, 0.); return; }
  float x = abs(vSide), core = exp(-x * x * 15.) + .045 * exp(-x * x * 2.2) * (1. - x);
  vec3 c = uNeutral ? GRAY : hue(vV);
  float power = uNeutral ? .3 : vF;
  vec3 light = c * (.03 + .55 * power * power + .12 * power) * uBase;
  if (uAmb > 0.) { // faíscas que correm pela ligação
    float s = fract(vT - uTime * (.10 + .22 * power) * (uDir < 0. ? -1. : 1.) + vSeed);
    light += mix(c, vec3(1.), .35) * exp(-pow((s - .5) * 26., 2.)) * (.04 + .8 * power) * uBase * uAmb;
  }
  if (uDir != 0.) { // a onda principal, com cauda
    float d = (uPos + (vSeed - .5) * .18 - mix(uD0, uD1, vT)) * uDir;
    float wave = d > 0. ? exp(-d * 5.5) : exp(d * 45.);
    vec3 w = uDir < 0. ? uWaveColor : mix(c, uWaveColor, .25);
    light += (w * 1.1 + vec3(.55) * exp(-abs(d) * 26.)) * wave * (.05 + 1.25 * power * power) * uBase;
  }
  o = vec4(light * core * grown, 0.);
}`;
const FLOOR_V = `${COMMON}${PROJECT}
uniform vec4 uBox; out vec2 vP;
void main() { vec2 q = vec2(gl_VertexID & 1, gl_VertexID >> 1) * 2. - 1.; vP = q; vec3 p = vec3(uBox.x + q.x * uBox.y, uBox.z, q.y * uBox.w);
  // perspectiva correta, para as linhas do piso ficarem retas
  vec3 s = project(p); float w = 1. / max(.001, s.z); gl_Position = clip(s.xy) * w; }`;
const FLOOR_F = `${COMMON}
in vec2 vP; out vec4 o; uniform vec4 uBox; uniform float uAlpha, uSweep, uSweepOn; uniform vec3 uWaveColor;
void main() {
  vec2 p = vP * uBox.yw / 58., g = abs(fract(p - .5) - .5) / fwidth(p), h = abs(fract(p - .5) - .5);
  float line = 1. - min(min(g.x, g.y), 1.), soft = exp(-min(h.x, h.y) * 14.);
  float fade = pow(max(0., 1. - length(vP)), 1.5);
  float d = (vP.x * uBox.y + uBox.x - uSweep) / 90.;
  vec3 c = vec3(.10, .20, .42) * (line * .55 + soft * .10) + uWaveColor * uSweepOn * exp(-d * d) * (line * .9 + soft * .3 + .05);
  o = vec4(c * fade * uAlpha, 0.);
}`;
const DUST_V = `${COMMON}${PROJECT}
layout(location=0) in vec4 aP; uniform vec3 uBox; uniform float uPx; out float vA;
void main() {
  vec3 q = aP.xyz; q.y = fract(q.y * .5 + .5 - uTime * (.004 + .008 * aP.w)) * 2. - 1.; q.x += sin(uTime * .12 + aP.w * 40.) * .02;
  vec3 p = project(vec3(uSize * .5, 0.) + q * uBox);
  gl_Position = clip(p.xy); gl_PointSize = (1.2 + 2.6 * aP.w * aP.w) * uPx * clamp(p.z, .5, 2.2);
  vA = (.08 + .5 * aP.w * aP.w) * (.55 + .45 * sin(uTime * (.4 + aP.w) + aP.w * 90.)) * smoothstep(1., .75, abs(q.y));
}`;
const DUST_F = `${COMMON} in float vA; out vec4 o; void main() { float d = length(gl_PointCoord - .5) * 2.; o = vec4(vec3(.42, .6, 1.) * vA * exp(-d * d * 4.) * (1. - d), 0.); }`;
const FULL_V = `#version 300 es
out vec2 vU; void main() { vU = vec2(gl_VertexID & 1, gl_VertexID >> 1) * 2.; gl_Position = vec4(vU * 2. - 1., 0., 1.); }`;
const DOWN_F = `#version 300 es
precision highp float; in vec2 vU; out vec4 o; uniform sampler2D uTex; uniform vec2 uStep; uniform float uCut;
void main() {
  vec3 c = vec3(0.);
  for (int i = 0; i < 4; i++) c += min(texture(uTex, vU + uStep * (vec2(i & 1, i >> 1) * 2. - 1.)).rgb, vec3(12.));
  c *= .25; float m = max(c.r, max(c.g, c.b)); o = vec4(c * max(0., m - uCut) / max(m, 1e-4), 1.);
}`;
const UP_F = `#version 300 es
precision highp float; in vec2 vU; out vec4 o; uniform sampler2D uTex; uniform vec2 uStep;
void main() {
  vec3 c = texture(uTex, vU).rgb * 4.;
  for (int i = 0; i < 4; i++) { vec2 d = vec2(i & 1, i >> 1) * 2. - 1.; c += texture(uTex, vU + uStep * d).rgb; c += texture(uTex, vU + uStep * (i < 2 ? vec2(d.x, 0.) : vec2(0., d.x))).rgb * 2.; }
  o = vec4(c / 16., 1.);
}`;
const FINAL_F = `#version 300 es
precision highp float; in vec2 vU; out vec4 o; uniform sampler2D uTex, uBloom; uniform vec2 uDrift; uniform float uAspect, uPulse; uniform vec3 uWaveColor;
float hash(vec2 p) { p = fract(p * vec2(123.34, 456.21)); p += dot(p, p + 45.32); return fract(p.x * p.y); }
void main() {
  vec2 p = (vU - .5) * vec2(uAspect, 1.);
  vec3 bg = mix(vec3(.010, .014, .030), vec3(.020, .032, .066), smoothstep(.9, .0, length(p * vec2(.8, 1.))));
  bg += vec3(.030, .020, .075) * exp(-dot(p - vec2(-.45, .25) - uDrift, p - vec2(-.45, .25) - uDrift) * 5.);
  bg += vec3(.006, .036, .060) * exp(-dot(p - vec2(.5, -.2) - uDrift, p - vec2(.5, -.2) - uDrift) * 5.);
  bg += uWaveColor * uPulse * .05 * exp(-dot(p, p) * 2.);
  vec4 s = texture(uTex, vU); vec3 c = s.rgb + texture(uBloom, vU).rgb * .11;
  // Comprime o brilho e mantém a cor: azul e vermelho são o dado.
  float m = max(c.r, max(c.g, c.b)); c = mix(c * (1. - exp(-m * 1.25)) / max(m, 1e-4), 1. - exp(-c * 1.25), .22);
  c = bg * (1. - s.a * .85) + c * (1. - bg * .6);
  c *= 1. - .35 * smoothstep(.55, 1.15, length(p * vec2(.85, 1.1)));
  o = vec4(c + (hash(vU * 971.) - .5) / 255., 1.);
}`;

export function createScene(canvas, onLost) {
  const gl = canvas.getContext("webgl2", { antialias: false, alpha: false, powerPreference: "high-performance" });
  if (!gl) return null;
  const float = gl.getExtension("EXT_color_buffer_float") || gl.getExtension("EXT_color_buffer_half_float");
  const sharper = gl.getExtension("EXT_texture_filter_anisotropic");
  const programs = {};
  try {
    for (const [name, v, f] of [["node", NODE_V, NODE_F], ["link", LINK_V, LINK_F], ["floor", FLOOR_V, FLOOR_F], ["dust", DUST_V, DUST_F], ["down", FULL_V, DOWN_F], ["up", FULL_V, UP_F], ["final", FULL_V, FINAL_F]]) {
      const p = gl.createProgram();
      for (const [type, text] of [[gl.VERTEX_SHADER, v], [gl.FRAGMENT_SHADER, f]]) {
        const sh = gl.createShader(type);
        gl.shaderSource(sh, text); gl.compileShader(sh);
        if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) throw new Error(`${name}: ${gl.getShaderInfoLog(sh)}`);
        gl.attachShader(p, sh);
      }
      gl.linkProgram(p);
      if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(`${name}: ${gl.getProgramInfoLog(p)}`);
      const at = {};
      for (let i = 0; i < gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS); i++) { const u = gl.getActiveUniform(p, i); at[u.name] = [gl.getUniformLocation(p, u.name), u.type]; }
      programs[name] = { p, at };
    }
  } catch (e) { console.warn("WebGL2 indisponível.", e); return null; }
  canvas.addEventListener("webglcontextlost", (e) => { e.preventDefault(); onLost(); });

  let current = null;
  function use(name, values) { current = programs[name]; gl.useProgram(current.p); set(values); }
  function set(values) {
    for (const [k, v] of Object.entries(values)) {
      const u = current.at[k];
      if (!u) continue;
      const [loc, type] = u;
      if (type === gl.FLOAT) gl.uniform1f(loc, v);
      else if (type === gl.FLOAT_VEC2) gl.uniform2fv(loc, v);
      else if (type === gl.FLOAT_VEC3) gl.uniform3fv(loc, v);
      else if (type === gl.FLOAT_VEC4) gl.uniform4fv(loc, v);
      else gl.uniform1i(loc, v);
    }
  }

  // ---------- dados por instância ----------
  const empty = gl.createVertexArray();
  function mesh(sizes) {
    const vao = gl.createVertexArray(), buffer = gl.createBuffer(), stride = sizes.reduce((a, b) => a + b) * 4;
    gl.bindVertexArray(vao); gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
    let at = 0;
    sizes.forEach((n, i) => { gl.enableVertexAttribArray(i); gl.vertexAttribPointer(i, n, gl.FLOAT, false, stride, at); gl.vertexAttribDivisor(i, 1); at += n * 4; });
    return { vao, buffer, n: 0, free() { gl.deleteVertexArray(vao); gl.deleteBuffer(buffer); if (this.tex) gl.deleteTexture(this.tex); } };
  }
  function fill(m, data, n) { gl.bindBuffer(gl.ARRAY_BUFFER, m.buffer); gl.bufferData(gl.ARRAY_BUFFER, data, gl.DYNAMIC_DRAW); m.n = n; }
  let nodes = new Map(), links = [];
  const dust = mesh([4]);
  gl.vertexAttribDivisor(0, 0);
  fill(dust, Float32Array.from({ length: DUST * 4 }, (_, i) => (i % 4 === 3 ? Math.random() : Math.random() * 2 - 1)), DUST);

  // ---------- telas intermediárias ----------
  let targets = [], width = 0, height = 0;
  function target(w, h) {
    const tex = gl.createTexture(), fbo = gl.createFramebuffer();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    if (float) gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, w, h, 0, gl.RGBA, gl.HALF_FLOAT, null);
    else gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
    for (const k of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, k, gl.LINEAR);
    for (const k of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, k, gl.CLAMP_TO_EDGE);
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
    return { tex, fbo, w, h };
  }
  function resize(w, h) {
    if (w === width && h === height) return;
    canvas.width = width = w; canvas.height = height = h;
    for (const t of targets) { gl.deleteTexture(t.tex); gl.deleteFramebuffer(t.fbo); }
    targets = [target(w, h)];
    for (let i = 1; i <= LEVELS; i++) targets.push(target(Math.max(1, w >> i), Math.max(1, h >> i)));
  }
  function pass(name, to, from, values) {
    gl.bindFramebuffer(gl.FRAMEBUFFER, to?.fbo ?? null); gl.viewport(0, 0, to?.w ?? width, to?.h ?? height);
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, from.tex);
    use(name, { uTex: 0, ...values });
    gl.bindVertexArray(empty); gl.drawArrays(gl.TRIANGLE_STRIP, 0, 3);
  }

  return {
    setNodes(cols) {
      const next = new Map();
      for (const c of cols) {
        const m = nodes.get(c.id) ?? mesh([4, 4]), a = new Float32Array(c.n * 8);
        nodes.delete(c.id); next.set(c.id, m);
        for (let i = 0, j = 0; i < c.n; i++, j += 8) {
          const v = c.level?.[i] ?? 0;
          a[j] = c.x[i]; a[j + 1] = c.y[i]; a[j + 2] = c.z[i]; a[j + 3] = c.r;
          a[j + 4] = c.before?.[i] ?? v; a[j + 5] = v; a[j + 6] = c.was?.[i] ?? 1; a[j + 7] = c.on?.[i] ?? 1;
        }
        fill(m, a, c.n);
        const wave = c.wave ?? (c.leads && c.rows);
        if (wave && m.images !== wave) {
          const s = waveData(wave, c.wave ? undefined : false);
          if (!m.tex || !m.trace) { if (m.tex) gl.deleteTexture(m.tex); m.tex = gl.createTexture(); }
          m.images = wave; m.trace = [c.wave ? 1 : s.h, s.w, c.wave ? (s.many ? .034 : .02) : .005];
          gl.bindTexture(gl.TEXTURE_2D, m.tex); gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
          gl.texImage2D(gl.TEXTURE_2D, 0, gl.R16F, s.wide, s.h, 0, gl.RED, gl.FLOAT, s.data);
          for (const k of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, k, gl.NEAREST);
          for (const k of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, k, gl.CLAMP_TO_EDGE);
        } else if (!wave && c.images && m.images !== c.images) {
          const s = c.images, px = signed(s);
          if (!m.tex || m.trace) { if (m.tex) gl.deleteTexture(m.tex); m.tex = gl.createTexture(); }
          m.images = s; m.trace = null;
          gl.bindTexture(gl.TEXTURE_2D_ARRAY, m.tex);
          gl.texImage3D(gl.TEXTURE_2D_ARRAY, 0, gl.R16F, s.w, s.h, c.n, 0, gl.RED, gl.FLOAT, px);
          gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MIN_FILTER, float ? gl.LINEAR_MIPMAP_LINEAR : gl.LINEAR);
          gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
          if (float) gl.generateMipmap(gl.TEXTURE_2D_ARRAY);
          if (sharper) gl.texParameterf(gl.TEXTURE_2D_ARRAY, sharper.TEXTURE_MAX_ANISOTROPY_EXT, 8);
          for (const k of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D_ARRAY, k, gl.CLAMP_TO_EDGE);
        }
      }
      for (const m of nodes.values()) m.free();
      nodes = next;
    },
    // list: { a, b, data (8 números por ligação), n, base, neutral, band, curve, dip, wide, from }
    setLinks(list) {
      while (links.length > list.length) links.pop().free();
      list.forEach((l, i) => { const m = links[i] ??= mesh([3, 3, 2]); fill(m, l.data, l.n); m.info = l; });
    },
    draw(f) { // f: W, H, scale, view, cam, dist, time, cols, k, sel, turn, grow, wave, floor
      resize(Math.max(2, Math.round(f.W * f.scale)), Math.max(2, Math.round(f.H * f.scale)));
      const { yaw, pitch } = f.cam, w = f.wave;
      const base = { uSize: [f.W, f.H], uScale: f.scale, uView: [f.view.x, f.view.y, f.view.k], uCam: [Math.cos(yaw), Math.sin(yaw), Math.cos(pitch), Math.sin(pitch)], uDist: f.dist, uTime: f.time };
      gl.bindFramebuffer(gl.FRAMEBUFFER, targets[0].fbo); gl.viewport(0, 0, width, height);
      gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT);
      gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
      const color = w.color;
      if (f.floor) {
        use("floor", { ...base, uBox: [f.floor.x, f.floor.w, f.floor.y, f.floor.d], uAlpha: f.floor.alpha, uSweep: f.floor.sweep ?? 0, uSweepOn: f.floor.sweep == null ? 0 : 1, uWaveColor: color });
        gl.bindVertexArray(empty); gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      }
      use("dust", { ...base, uBox: [f.W * .75, f.H * .7, f.H * .6], uPx: f.scale });
      gl.bindVertexArray(dust.vao); gl.drawArrays(gl.POINTS, 0, DUST);
      // De trás para a frente: neurônios da coluna e, depois, as ligações que terminam nela.
      const far = [...f.cols].sort((a, b) => a.far - b.far), order = new Map(far.map((c, i) => [c.id, i]));
      const after = far.map(() => []);
      for (const m of links) after[Math.min(order.get(m.info.a) ?? 0, order.get(m.info.b) ?? 0)]?.push(m);
      const strands = (list) => {
        if (!list.length) return;
        use("link", { ...base, uPos: w.pos ?? 0, uDir: w.dir, uWaveColor: color, uGrow: f.grow });
        for (const l of list) {
          const s = l.info;
          if (!l.n) continue;
          set({ uCurve: s.curve, uDip: s.dip, uWide: s.wide, uBand: s.band, uBase: s.base, uD0: s.d0, uD1: s.d1, uNeutral: s.neutral, uFrom: s.from, uAmb: s.neutral ? w.ambient * .4 : w.ambient });
          gl.bindVertexArray(l.vao); gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, (SEG + 1) * 2, l.n);
        }
      };
      const flat = f.turn < .8; // no plano, os neurônios ficam sempre por cima das linhas
      if (flat) strands(links);
      far.forEach((c, i) => {
        const m = nodes.get(c.id);
        if (m?.n) {
          use("node", { ...base, uK: f.k, uSel: f.sel, uTurn: f.turn, uTile: !!m.tex, uFlash: w.flash(c), uFlashColor: color, uMaps: 1, uWave: 2, uTrace: m.trace ?? [0, 0, 0] });
          if (m.tex) { gl.activeTexture(m.trace ? gl.TEXTURE2 : gl.TEXTURE1); gl.bindTexture(m.trace ? gl.TEXTURE_2D : gl.TEXTURE_2D_ARRAY, m.tex); }
          gl.bindVertexArray(m.vao); gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, m.n);
        }
        if (!flat) strands(after[i]);
      });
      gl.disable(gl.BLEND);
      for (let i = 1; i <= LEVELS; i++) pass("down", targets[i], targets[i - 1], { uStep: [.5 / targets[i - 1].w, .5 / targets[i - 1].h], uCut: i === 1 ? .45 : 0 });
      gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE);
      for (let i = LEVELS; i > 1; i--) pass("up", targets[i - 1], targets[i], { uStep: [1 / targets[i].w, 1 / targets[i].h] });
      gl.disable(gl.BLEND);
      gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, targets[1].tex);
      pass("final", null, targets[0], { uBloom: 1, uDrift: [-yaw * .12, pitch * .1], uAspect: f.W / f.H, uPulse: w.pulse, uWaveColor: color });
    },
  };
}
