// HD Map Review – client
'use strict';
const $ = s => document.querySelector(s);
const MARKS = ['SOLID_WHITE','DASHED_WHITE','DOUBLE_SOLID_WHITE','DOUBLE_DASH_WHITE','SOLID_DASH_WHITE','DASH_SOLID_WHITE',
  'SOLID_YELLOW','DASHED_YELLOW','DOUBLE_SOLID_YELLOW','DOUBLE_DASH_YELLOW','SOLID_DASH_YELLOW','DASH_SOLID_YELLOW',
  'SOLID_BLUE','NONE','UNKNOWN'];
const LINE_TYPES = MARKS.concat(['CURB','VIRTUAL_EDGE','PARKING_EDGE']);
const GEOM = {lane_lines:['points'], stop_lines:['points'], crosswalks:['edge1','edge2'], intersections:['polygon'],
  lanes:['left_boundary','right_boundary','centerline']};
const ISSUE_COL = {lane:'lanes', lane_line:'lane_lines', crosswalk:'crosswalks', stop_line:'stop_lines', intersection:'intersections'};
const S = {meta:null, map:null, view:{cx:0, cy:0, scale:2}, layer:'paint', sel:null, mode:'select', draw:[],
  hist:[], fut:[], dirty:false, issues:[], issueIdx:-1, cam:null, camImg:null, show:{lanes:true, center:true, lines:true,
  xw:true, inter:true, ids:false, issues:true}, ground:null, tiles:new Map(), linkFrom:null, lane2:[]};

// ------------------------------------------------------------------ helpers
const clone = o => JSON.parse(JSON.stringify(o));
function els(col){ return S.map[col] || (S.map[col] = []); }
function get(col, id){ return els(col).find(e => e.id === id); }
function nextId(col){ return els(col).reduce((m, e) => Math.max(m, e.id), -1) + 1; }
function status(t){ $('#status').textContent = t; }
function groundZ(x, y){
  const g = S.meta.ground; if (!S.ground) return 0;
  const c = Math.round((x - g.x0) / g.res - 0.5), r = Math.round((y - g.y0) / g.res - 0.5);
  if (r < 0 || c < 0 || r >= g.shape[0] || c >= g.shape[1]) return 0;
  return S.ground[r * g.shape[1] + c];
}
function P(x, y){ return [+x.toFixed(3), +y.toFixed(3), +groundZ(x, y).toFixed(3)]; }
function dist2seg(p, a, b){
  const vx = b[0]-a[0], vy = b[1]-a[1]; const L = vx*vx + vy*vy;
  let t = L ? ((p[0]-a[0])*vx + (p[1]-a[1])*vy) / L : 0; t = Math.max(0, Math.min(1, t));
  const dx = a[0] + t*vx - p[0], dy = a[1] + t*vy - p[1]; return [Math.hypot(dx, dy), t];
}
function polyDist(p, pts, closed){
  let best = [1e9, -1, 0]; const n = pts.length;
  for (let i = 0; i < n - (closed ? 0 : 1); i++){
    const [d, t] = dist2seg(p, pts[i], pts[(i+1) % n]); if (d < best[0]) best = [d, i, t];
  } return best;
}
function inPoly(p, poly){
  let c = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++){
    const a = poly[i], b = poly[j];
    if (((a[1] > p[1]) !== (b[1] > p[1])) && (p[0] < (b[0]-a[0]) * (p[1]-a[1]) / (b[1]-a[1]) + a[0])) c = !c;
  } return c;
}
function laneOutline(l){ return l.left_boundary.concat(l.right_boundary.slice().reverse()); }
function xwPoly(x){ return [x.edge1[0], x.edge1[1], x.edge2[1], x.edge2[0]]; }
function arclen(pts){ const c = [0]; for (let i = 1; i < pts.length; i++) c.push(c[i-1] + Math.hypot(pts[i][0]-pts[i-1][0], pts[i][1]-pts[i-1][1])); return c; }
function resampleN(pts, n){
  const c = arclen(pts), L = c[c.length-1], out = [];
  for (let k = 0; k < n; k++){
    const s = L * k / (n - 1); let i = 1; while (i < c.length - 1 && c[i] < s) i++;
    const t = (s - c[i-1]) / Math.max(c[i] - c[i-1], 1e-9), a = pts[i-1], b = pts[i];
    out.push([a[0] + t*(b[0]-a[0]), a[1] + t*(b[1]-a[1]), (a[2]||0) + t*((b[2]||0)-(a[2]||0))]);
  } return out;
}
function offsetLine(c, off){
  return c.map((p, i) => {
    const a = c[Math.max(i-1, 0)], b = c[Math.min(i+1, c.length-1)];
    let tx = b[0]-a[0], ty = b[1]-a[1]; const L = Math.hypot(tx, ty) || 1; tx /= L; ty /= L;
    return P(p[0] - ty*off, p[1] + tx*off);
  });
}
function recomputeCenter(l){
  const n = Math.max(l.left_boundary.length, l.right_boundary.length, 2);
  const a = resampleN(l.left_boundary, n), b = resampleN(l.right_boundary, n);
  l.centerline = a.map((p, i) => [+((p[0]+b[i][0])/2).toFixed(3), +((p[1]+b[i][1])/2).toFixed(3), +((p[2]+b[i][2])/2).toFixed(3)]);
}
// Douglas–Peucker: drop points closer than tol (m) to the simplified line; endpoints kept.
function simplify(pts, tol){
  if (pts.length < 3) return pts.slice();
  const keep = new Uint8Array(pts.length); keep[0] = keep[pts.length - 1] = 1; const st = [[0, pts.length - 1]];
  while (st.length){ const [a, b] = st.pop(); let dm = -1, im = -1;
    for (let i = a + 1; i < b; i++){ const d = dist2seg(pts[i], pts[a], pts[b])[0]; if (d > dm){ dm = d; im = i; } }
    if (dm > tol){ keep[im] = 1; st.push([a, im], [im, b]); } }
  return pts.filter((p, i) => keep[i]);
}
// Smooth curve through the clicked points (centripetal Catmull-Rom), one vertex every ~step m.
// The clicked points themselves stay on the curve unchanged (so snapped endpoints still connect).
function spline(ctrl, step){
  step = step || 0.5;
  if (ctrl.length < 3) return ctrl.slice();
  const n = ctrl.length, out = [];
  const pt = i => i < 0 ? [2*ctrl[0][0] - ctrl[1][0], 2*ctrl[0][1] - ctrl[1][1]]
                 : i >= n ? [2*ctrl[n-1][0] - ctrl[n-2][0], 2*ctrl[n-1][1] - ctrl[n-2][1]] : ctrl[i];
  const lerp = (p, q, ta, tb, t) => { const u = (t - ta) / (tb - ta || 1e-9); return [p[0] + u*(q[0]-p[0]), p[1] + u*(q[1]-p[1])]; };
  for (let i = 0; i < n - 1; i++){
    const p0 = pt(i-1), p1 = ctrl[i], p2 = ctrl[i+1], p3 = pt(i+2);
    const t0 = 0, t1 = t0 + Math.max(Math.sqrt(Math.hypot(p1[0]-p0[0], p1[1]-p0[1])), 1e-3),
          t2 = t1 + Math.max(Math.sqrt(Math.hypot(p2[0]-p1[0], p2[1]-p1[1])), 1e-3),
          t3 = t2 + Math.max(Math.sqrt(Math.hypot(p3[0]-p2[0], p3[1]-p2[1])), 1e-3);
    const m = Math.max(1, Math.min(400, Math.ceil(Math.hypot(p2[0]-p1[0], p2[1]-p1[1]) / step)));
    out.push(p1);
    for (let k = 1; k < m; k++){ const t = t1 + (t2 - t1) * k / m;
      const A1 = lerp(p0, p1, t0, t1, t), A2 = lerp(p1, p2, t1, t2, t), A3 = lerp(p2, p3, t2, t3, t);
      const B1 = lerp(A1, A2, t0, t2, t), B2 = lerp(A2, A3, t1, t3, t), C = lerp(B1, B2, t1, t2, t);
      out.push(S.meta ? P(C[0], C[1]) : [C[0], C[1], 0]); }
  }
  out.push(ctrl[n-1]);
  return out;
}
const curveOn = () => $('#curve') && $('#curve').checked && (S.mode === 'line' || S.mode === 'lane');
function smooth(pts){
  if (pts.length < 4) return pts;
  return pts.map((p, i) => {
    if (i === 0 || i === pts.length - 1) return p;
    const a = pts[i-1], b = pts[i+1];
    return [+(0.25*a[0] + 0.5*p[0] + 0.25*b[0]).toFixed(3), +(0.25*a[1] + 0.5*p[1] + 0.25*b[1]).toFixed(3), p[2]];
  });
}

// ------------------------------------------------------------------ undo / redo
function begin(items){   // items: [[col, id], ...]
  const seen = new Set(); const rec = [];
  for (const [col, id] of items){ const k = col + ':' + id; if (seen.has(k)) continue; seen.add(k);
    const e = get(col, id); rec.push({col, id, before: e ? clone(e) : null}); }
  S.hist.push(rec); S.fut = []; if (S.hist.length > 300) S.hist.shift(); S.dirty = true;
}
function applySnap(rec, key){
  const out = [];
  for (const it of rec){
    const arr = els(it.col); const i = arr.findIndex(e => e.id === it.id);
    out.push({col: it.col, id: it.id, before: i >= 0 ? clone(arr[i]) : null});
    if (it[key] === null){ if (i >= 0) arr.splice(i, 1); }
    else if (i >= 0) arr[i] = clone(it[key]); else arr.push(clone(it[key]));
  } return out;
}
function undo(){ const r = S.hist.pop(); if (!r) return; S.fut.push(applySnap(r, 'before')); S.dirty = true; afterEdit(); }
function redo(){ const r = S.fut.pop(); if (!r) return; S.hist.push(applySnap(r, 'before')); S.dirty = true; afterEdit(); }
function afterEdit(){ renderProps(); draw(); drawCam(); updateProgress(); }

// ------------------------------------------------------------------ view transform
const cv = $('#map'), ctx = cv.getContext('2d');
function w2s(p){ return [(p[0] - S.view.cx) * S.view.scale + cv.width/2, (S.view.cy - p[1]) * S.view.scale + cv.height/2]; }
function s2w(x, y){ return [(x - cv.width/2) / S.view.scale + S.view.cx, S.view.cy - (y - cv.height/2) / S.view.scale]; }
function resize(){
  const r = cv.parentElement.getBoundingClientRect(); cv.width = r.width * devicePixelRatio; cv.height = r.height * devicePixelRatio;
  const c2 = $('#cam'), r2 = c2.getBoundingClientRect(); c2.width = r2.width * devicePixelRatio; c2.height = r2.height * devicePixelRatio;
  draw(); drawCam();
}

// ------------------------------------------------------------------ tiles
function tileImg(layer, z, tx, ty){
  const k = `${layer}/${z}/${tx}/${ty}`; let t = S.tiles.get(k);
  if (!t){ t = new Image(); t.onload = () => draw(); t.src = `/tile/${k}`; S.tiles.set(k, t);
    if (S.tiles.size > 1500){ const first = S.tiles.keys().next().value; S.tiles.delete(first); } }
  return t;
}
function drawTiles(){
  const g = S.meta.grid, res = g.res_hi, T = S.meta.tile;
  const mpp = 1 / S.view.scale * devicePixelRatio;
  let z = Math.max(0, Math.min(S.meta.levels - 1, Math.floor(Math.log2(Math.max(mpp / res, 1)))));
  const tw = T * res * (1 << z);
  const [x0, y1] = s2w(0, 0), [x1, y0] = s2w(cv.width, cv.height);
  const tx0 = Math.floor((x0 - g.x0) / tw), tx1 = Math.floor((x1 - g.x0) / tw);
  const ty0 = Math.floor((y0 - g.y0) / tw), ty1 = Math.floor((y1 - g.y0) / tw);
  ctx.imageSmoothingEnabled = S.view.scale < 30;
  for (let tx = Math.max(tx0, 0); tx <= tx1; tx++) for (let ty = Math.max(ty0, 0); ty <= ty1; ty++){
    const im = tileImg(S.layer, z, tx, ty); if (!im.complete || !im.naturalWidth) continue;
    const a = w2s([g.x0 + tx*tw, g.y0 + (ty+1)*tw]), b = w2s([g.x0 + (tx+1)*tw, g.y0 + ty*tw]);
    ctx.drawImage(im, a[0], a[1], b[0]-a[0] + 0.5, b[1]-a[1] + 0.5);
  }
}

// ------------------------------------------------------------------ drawing (map)
function lineStyle(ln){
  const m = ln.mark_type || 'NONE';
  if (m === 'CURB') return {c:'#ef5350', w:2};
  if (m === 'VIRTUAL_EDGE') return {c:'#ef5350', w:1.2, dash:[6,5]};
  if (m === 'PARKING_EDGE') return {c:'#f48fb1', w:1.5, dash:[3,4]};
  if (m === 'NONE' || ln.virtual) return {c:'#9e9e9e', w:1, dash:[4,4]};
  const y = m.includes('YELLOW'), d = m.includes('DASH'), dbl = m.startsWith('DOUBLE');
  return {c: y ? '#ffd54f' : (m.includes('BLUE') ? '#42a5f5' : '#ffffff'), w: dbl ? 3 : 2, dashM: d, dbl};
}
function strokePoly(pts, closed){
  if (!pts || pts.length < 2) return; ctx.beginPath();
  pts.forEach((p, i) => { const s = w2s(p); i ? ctx.lineTo(s[0], s[1]) : ctx.moveTo(s[0], s[1]); });
  if (closed) ctx.closePath(); ctx.stroke();
}
function fillPoly(pts){ if (!pts || pts.length < 3) return; ctx.beginPath();
  pts.forEach((p, i) => { const s = w2s(p); i ? ctx.lineTo(s[0], s[1]) : ctx.moveTo(s[0], s[1]); }); ctx.closePath(); ctx.fill(); }
function laneColor(l, a){
  if (l.is_intersection) return `rgba(186,104,200,${a})`;
  if (l.lane_type === 'PARKING') return `rgba(38,198,218,${a})`;
  if (String(l.direction).startsWith('against') || l.direction === 'inbound_arm') return `rgba(255,152,0,${a})`;
  return `rgba(102,187,106,${a})`;
}
function arrow(pts){
  if (pts.length < 3) return; const c = arclen(pts), L = c[c.length-1];
  for (let s = Math.min(6, L/2); s < L; s += 15){
    let i = 1; while (i < c.length - 1 && c[i] < s) i++;
    const a = w2s(pts[i-1]), b = w2s(pts[i]); const ang = Math.atan2(b[1]-a[1], b[0]-a[0]);
    const m = [(a[0]+b[0])/2, (a[1]+b[1])/2], r = Math.max(4, Math.min(10, S.view.scale * 0.8));
    ctx.beginPath(); ctx.moveTo(m[0] + r*Math.cos(ang), m[1] + r*Math.sin(ang));
    ctx.lineTo(m[0] + r*Math.cos(ang+2.5), m[1] + r*Math.sin(ang+2.5)); ctx.lineTo(m[0] + r*Math.cos(ang-2.5), m[1] + r*Math.sin(ang-2.5));
    ctx.closePath(); ctx.fill();
  }
}
function label(p, t, col){ const s = w2s(p); ctx.fillStyle = col || '#e0f2f1'; ctx.font = `${11*devicePixelRatio}px sans-serif`; ctx.fillText(t, s[0]+3, s[1]-3); }
function draw(){
  if (!S.meta) return;
  ctx.setTransform(1,0,0,1,0,0); ctx.fillStyle = '#000'; ctx.fillRect(0, 0, cv.width, cv.height);
  drawTiles(); if (!S.map) return;
  const dpr = devicePixelRatio; ctx.lineCap = 'round'; ctx.lineJoin = 'round';
  if (S.show.inter) for (const it of els('intersections')){ ctx.fillStyle = 'rgba(66,165,245,0.13)'; fillPoly(it.polygon);
    ctx.strokeStyle = 'rgba(66,165,245,0.7)'; ctx.lineWidth = 1*dpr; ctx.setLineDash([5*dpr,4*dpr]); strokePoly(it.polygon, true); ctx.setLineDash([]); }
  if (S.show.lanes) for (const l of els('lanes')){ ctx.fillStyle = laneColor(l, l.is_intersection ? 0.10 : 0.22); fillPoly(laneOutline(l)); }
  if (S.show.lines) for (const ln of els('lane_lines')){
    const st = lineStyle(ln); ctx.strokeStyle = st.c; ctx.lineWidth = st.w * dpr;
    if (st.dash) ctx.setLineDash(st.dash.map(v => v*dpr)); else if (st.dashM) ctx.setLineDash([3*S.view.scale, 3*S.view.scale]);
    strokePoly(ln.points); ctx.setLineDash([]);
  }
  if (S.show.xw){
    for (const x of els('crosswalks')){ ctx.strokeStyle = '#e040fb'; ctx.lineWidth = 2*dpr; strokePoly(xwPoly(x), true);
      ctx.fillStyle = 'rgba(224,64,251,0.15)'; fillPoly(xwPoly(x)); }
    for (const s of els('stop_lines')){ ctx.strokeStyle = '#ff1744'; ctx.lineWidth = 4*dpr; strokePoly(s.points); }
  }
  if (S.show.center) for (const l of els('lanes')){
    ctx.strokeStyle = l.is_intersection ? 'rgba(206,147,216,0.9)' : 'rgba(165,214,167,0.9)'; ctx.lineWidth = 1*dpr;
    strokePoly(l.centerline); ctx.fillStyle = ctx.strokeStyle; arrow(l.centerline);
  }
  if (S.show.ids){
    for (const l of els('lanes')) label(l.centerline[Math.floor(l.centerline.length/2)], 'L' + l.id, '#c8e6c9');
    for (const ln of els('lane_lines')) label(ln.points[Math.floor(ln.points.length/2)], 'b' + ln.id, '#bbb');
    for (const x of els('crosswalks')) label(x.edge1[0], 'X' + x.id, '#ea80fc');
    for (const it of els('intersections')) label(it.polygon[0], 'I' + it.id, '#90caf9');
  }
  // reviewed tick marks
  for (const col of Object.keys(GEOM)) for (const e of els(col)) if (e.reviewed){
    const g = e[GEOM[col][0]]; if (!g || !g.length) continue; const s = w2s(g[Math.floor(g.length/2)]);
    ctx.fillStyle = '#00e676'; ctx.beginPath(); ctx.arc(s[0], s[1], 3*dpr, 0, 7); ctx.fill(); }
  // issues
  if (S.show.issues) for (const is of S.issues){ if (is.severity === 'info' && !$('#showinfo').checked) continue;
    const s = w2s([is.x, is.y]); ctx.fillStyle = is.severity === 'error' ? '#ef5350' : '#ffb74d';
    ctx.beginPath(); ctx.moveTo(s[0], s[1] - 7*dpr); ctx.lineTo(s[0] - 6*dpr, s[1] + 5*dpr); ctx.lineTo(s[0] + 6*dpr, s[1] + 5*dpr); ctx.closePath(); ctx.fill(); }
  // selection
  if (S.sel){ const e = get(S.sel.col, S.sel.id);
    if (e){ ctx.strokeStyle = '#00e5ff'; ctx.lineWidth = 2.5*dpr;
      for (const k of GEOM[S.sel.col]) strokePoly(e[k], S.sel.col === 'intersections');
      if (S.sel.col === 'crosswalks') strokePoly(xwPoly(e), true);
      ctx.fillStyle = '#00e5ff';
      for (const k of GEOM[S.sel.col]) for (const p of e[k]){ const s = w2s(p); ctx.fillRect(s[0]-3*dpr, s[1]-3*dpr, 6*dpr, 6*dpr); }
      if (S.sel.col === 'lanes'){ // topology hints
        for (const id of e.successors || []){ const n = get('lanes', id); if (n){ ctx.strokeStyle = '#69f0ae'; ctx.lineWidth = 3*dpr; strokePoly(n.centerline); } }
        for (const id of e.predecessors || []){ const n = get('lanes', id); if (n){ ctx.strokeStyle = '#ffab40'; ctx.lineWidth = 3*dpr; strokePoly(n.centerline); } }
      }
    }
  }
  // drawing in progress
  if (S.draw.length || S.stroke){
    const pts = S.draw.concat(S.stroke ? S.stroke : (S.mouseW ? [S.mouseW] : []));
    ctx.strokeStyle = '#ffff00'; ctx.lineWidth = 2*dpr;
    if (S.stroke || !curveOn()) strokePoly(pts, S.mode === 'poly');
    else { strokePoly(spline(pts, 0.25)); ctx.strokeStyle = 'rgba(255,255,0,.35)'; ctx.lineWidth = 1*dpr; strokePoly(pts); }
    ctx.fillStyle = '#ffff00'; for (const p of S.draw){ const s = w2s(p); ctx.fillRect(s[0]-3*dpr, s[1]-3*dpr, 6*dpr, 6*dpr); } }
  // camera pose
  if (S.cam){ const e = S.cam.ego, s = w2s(e); ctx.save(); ctx.translate(s[0], s[1]); ctx.rotate(-e[2]);
    ctx.fillStyle = '#00e5ff'; ctx.beginPath(); ctx.moveTo(12*dpr, 0); ctx.lineTo(-8*dpr, 6*dpr); ctx.lineTo(-8*dpr, -6*dpr); ctx.closePath(); ctx.fill(); ctx.restore(); }
}

// ------------------------------------------------------------------ hit testing
function hit(w){
  const tol = 7 * devicePixelRatio / S.view.scale; let best = null;
  const consider = (col, id, d, pri) => { if (d < tol && (!best || d + pri*tol*0.3 < best.d + best.pri*tol*0.3)) best = {col, id, d, pri}; };
  if (S.show.lines) for (const ln of els('lane_lines')) consider('lane_lines', ln.id, polyDist(w, ln.points)[0], 0);
  if (S.show.xw){ for (const s of els('stop_lines')) consider('stop_lines', s.id, polyDist(w, s.points)[0], 0);
    for (const x of els('crosswalks')) consider('crosswalks', x.id, inPoly(w, xwPoly(x)) ? tol*0.5 : polyDist(w, xwPoly(x), true)[0], 1); }
  if (S.show.center || S.show.lanes) for (const l of els('lanes')){
    consider('lanes', l.id, polyDist(w, l.centerline)[0], 1);
    if (S.show.lanes && inPoly(w, laneOutline(l))) consider('lanes', l.id, tol*0.8, l.is_intersection ? 3 : 2);
  }
  if (S.show.inter) for (const it of els('intersections')) consider('intersections', it.id, inPoly(w, it.polygon) ? tol*0.95 : polyDist(w, it.polygon, true)[0], 4);
  return best;
}
function hitVertex(w){
  if (!S.sel) return null; const e = get(S.sel.col, S.sel.id); if (!e) return null;
  const tol = 7 * devicePixelRatio / S.view.scale; let best = null;
  for (const k of GEOM[S.sel.col]) e[k].forEach((p, i) => { const d = Math.hypot(p[0]-w[0], p[1]-w[1]); if (d < tol && (!best || d < best.d)) best = {k, i, d}; });
  return best;
}
function sharedVertices(p){
  const out = [];
  for (const col of Object.keys(GEOM)) for (const e of els(col)) for (const k of GEOM[col])
    e[k].forEach((q, i) => { if (Math.hypot(q[0]-p[0], q[1]-p[1]) < 0.08) out.push({col, id:e.id, k, i}); });
  return out;
}
function snapPoint(w){
  const tol = 8 * devicePixelRatio / S.view.scale; let best = null;
  for (const col of Object.keys(GEOM)) for (const e of els(col)) for (const k of GEOM[col]) for (const q of e[k]){
    const d = Math.hypot(q[0]-w[0], q[1]-w[1]); if (d < tol && (!best || d < best.d)) best = {d, q}; }
  return best ? [best.q[0], best.q[1], best.q[2]] : P(w[0], w[1]);
}

// ------------------------------------------------------------------ mouse
let drag = null;
cv.addEventListener('wheel', ev => { ev.preventDefault();
  const r = cv.getBoundingClientRect(), x = (ev.clientX - r.left) * devicePixelRatio, y = (ev.clientY - r.top) * devicePixelRatio;
  const w = s2w(x, y); const f = Math.exp(-ev.deltaY * 0.0015); S.view.scale = Math.max(0.2, Math.min(400, S.view.scale * f));
  const w2 = s2w(x, y); S.view.cx += w[0] - w2[0]; S.view.cy += w[1] - w2[1]; draw(); }, {passive:false});
cv.addEventListener('contextmenu', ev => ev.preventDefault());
function evW(ev){ const r = cv.getBoundingClientRect(); return s2w((ev.clientX - r.left) * devicePixelRatio, (ev.clientY - r.top) * devicePixelRatio); }
cv.addEventListener('mousedown', ev => {
  const w = evW(ev); S.skipClick = false;
  if (ev.button === 2){ // delete vertex
    const v = hitVertex(w); if (v){ const e = get(S.sel.col, S.sel.id); const min = S.sel.col === 'intersections' ? 3 : 2;
      if (e[v.k].length > min && S.sel.col !== 'crosswalks'){ begin([[S.sel.col, S.sel.id]]); e[v.k].splice(v.i, 1);
        if (S.sel.col === 'lanes' && v.k !== 'centerline') recomputeCenter(e); afterEdit(); } }
    return; }
  if (ev.button === 1 || (ev.button === 0 && (ev.altKey || S.space))){ drag = {pan:true, x:ev.clientX, y:ev.clientY}; return; }
  if (ev.button === 0 && (S.mode === 'line' || S.mode === 'lane' || S.mode === 'poly')){ // maybe a freehand sketch
    drag = {stroke:true, x:ev.clientX, y:ev.clientY, moved:false, pts:[snapPoint(w)]}; return; }
  if (S.mode !== 'select') return;
  const v = hitVertex(w);
  if (v){ const e = get(S.sel.col, S.sel.id); const p0 = e[v.k][v.i];
    const group = $('#linked').checked ? sharedVertices(p0) : [{col:S.sel.col, id:S.sel.id, k:v.k, i:v.i}];
    begin(group.map(g => [g.col, g.id])); drag = {vertex:true, group, moved:false}; return; }
  drag = {pan:true, x:ev.clientX, y:ev.clientY, click:true, w};
});
window.addEventListener('mousemove', ev => {
  if (!S.meta) return; const w = evW(ev); S.mouseW = (S.mode !== 'select' && S.mode !== 'link') ? w : null;
  $('#pos').textContent = `x ${w[0].toFixed(2)}  y ${w[1].toFixed(2)}`;
  if (!drag){ if (S.draw.length) draw(); return; }
  if (drag.pan){ const dx = ev.clientX - drag.x, dy = ev.clientY - drag.y;
    if (Math.abs(dx) + Math.abs(dy) > 3) drag.click = false;
    S.view.cx -= dx * devicePixelRatio / S.view.scale; S.view.cy += dy * devicePixelRatio / S.view.scale; drag.x = ev.clientX; drag.y = ev.clientY; draw(); }
  else if (drag.vertex){ drag.moved = true;
    for (const g of drag.group){ const e = get(g.col, g.id); const p = e[g.k][g.i]; e[g.k][g.i] = [+w[0].toFixed(3), +w[1].toFixed(3), p[2]]; }
    draw(); }
  else if (drag.stroke){
    if (!drag.moved && Math.abs(ev.clientX - drag.x) + Math.abs(ev.clientY - drag.y) > 6) drag.moved = true;
    if (!drag.moved) return;
    const last = drag.pts[drag.pts.length - 1];
    if (Math.hypot(w[0]-last[0], w[1]-last[1]) > 3 * devicePixelRatio / S.view.scale) drag.pts.push(P(w[0], w[1]));
    S.stroke = drag.pts; draw(); }
});
window.addEventListener('mouseup', ev => {
  if (!drag) return; const d = drag; drag = null;
  if (d.stroke){ S.stroke = null;
    if (!d.moved) return;            // plain click: the click handler adds the point
    S.skipClick = true;
    const pts = d.pts.slice(); pts[pts.length - 1] = snapPoint(pts[pts.length - 1]);   // snap the stroke end too
    const px = devicePixelRatio / S.view.scale;    // metres per screen pixel
    let ctrl = simplify(pts, Math.max(S.mode === 'poly' ? 0.3 : 0.08, (S.mode === 'poly' ? 4 : 2) * px));
    if (S.mode === 'poly' && ctrl.length > 3 && Math.hypot(ctrl[0][0] - ctrl[ctrl.length-1][0], ctrl[0][1] - ctrl[ctrl.length-1][1]) < 12 * px) ctrl.pop();  // closed loop
    S.draw = S.draw.concat(ctrl);
    finishDraw(); return; }
  if (d.vertex){ if (!d.moved) S.hist.pop();
    else { for (const g of d.group){ if (g.col === 'lanes' && g.k !== 'centerline') recomputeCenter(get('lanes', g.id)); } afterEdit(); } return; }
  if (d.pan && !d.click) S.skipClick = true;   // a pan drag must not also drop a drawing point
  if (d.pan && d.click){ // a click
    if (ev.shiftKey){ showView(d.w[0], d.w[1]); return; }
    const h = hit(d.w); select(h ? {col:h.col, id:h.id} : null);
  }
});
cv.addEventListener('click', ev => {
  const w = evW(ev);
  if (S.skipClick || S.space || ev.altKey){ S.skipClick = false; return; }   // end of a freehand sketch or a pan
  if (S.mode === 'select') return;
  if (S.mode === 'link'){ const h = hit(w); if (!h || h.col !== 'lanes') return;
    if (!S.linkFrom){ S.linkFrom = h.id; select({col:'lanes', id:h.id}); status('link: now click the lane that follows L' + h.id); return; }
    toggleLink(S.linkFrom, h.id); S.linkFrom = null; setMode('select'); return; }
  if (S.mode === 'lane2'){ const h = hit(w); if (!h) return;
    let pts = null; const e = get(h.col, h.id);
    if (h.col === 'lane_lines' || h.col === 'stop_lines') pts = e.points;
    else if (h.col === 'lanes'){ const dl = polyDist(w, e.left_boundary)[0], dr = polyDist(w, e.right_boundary)[0]; pts = dl < dr ? e.left_boundary : e.right_boundary; }
    if (!pts) return; S.lane2.push({pts, w}); status(S.lane2.length === 1 ? 'now click the RIGHT boundary' : '');
    if (S.lane2.length === 2) makeLaneBetween(); return; }
  S.draw.push(snapPoint(w));
  if (S.mode === 'stop' && S.draw.length === 2) finishDraw();
  else if (S.mode === 'xw' && S.draw.length === 3) finishDraw();
  draw();
});
cv.addEventListener('dblclick', ev => {
  const w = evW(ev);
  if (S.mode !== 'select'){ if (S.draw.length > 1) { S.draw.pop(); finishDraw(); } return; }
  if (!S.sel) return; const e = get(S.sel.col, S.sel.id); if (!e || S.sel.col === 'crosswalks') return;
  let best = null; for (const k of GEOM[S.sel.col]){ const [d, i] = polyDist(w, e[k], S.sel.col === 'intersections'); if (!best || d < best.d) best = {d, i, k}; }
  if (best && best.d < 10 * devicePixelRatio / S.view.scale){ begin([[S.sel.col, S.sel.id]]); e[best.k].splice(best.i + 1, 0, P(w[0], w[1])); afterEdit(); }
});

// ------------------------------------------------------------------ editing ops
function setMode(m){ S.mode = m; S.draw = []; S.lane2 = []; S.linkFrom = null;
  document.querySelectorAll('header button[data-mode]').forEach(b => b.classList.toggle('on', b.dataset.mode === m));
  const hint = {line:' — drag to sketch, or click points then Enter / double-click; Backspace removes the last point',
    lane:' — drag to sketch the centreline, or click points then Enter; Backspace removes the last point',
    poly:' — drag around the area, or click corners then Enter; Backspace removes the last point',
    lane2:' — click LEFT boundary', stop:' — click both ends', xw:' — click 2 points along one edge, then 1 for the width'}[m] || '';
  status(m === 'select' ? 'select' : 'mode: ' + m + hint); draw(); }
document.querySelectorAll('header button[data-mode]').forEach(b => b.onclick = () => {
  if (b.dataset.mode === 'link' && S.sel && S.sel.col === 'lanes'){ setMode('link'); S.linkFrom = S.sel.id; status('link: click the lane that follows L' + S.sel.id); }
  else setMode(b.dataset.mode); });
function finishDraw(){
  let pts = S.draw; S.draw = []; let col, e;
  if (curveOn() && pts.length >= 3) pts = simplify(spline(pts, 0.5), 0.02);
  if (S.mode === 'line' && pts.length >= 2){ col = 'lane_lines'; e = Object.assign({id: nextId(col), kind:'line', mark_type:'SOLID_WHITE', virtual:false}, S.lineStyle || {}, {points:pts, source:'manual'}); }
  else if (S.mode === 'stop' && pts.length === 2){ col = 'stop_lines'; e = {id: nextId(col), points:pts, source:'manual'}; }
  else if (S.mode === 'xw' && pts.length === 3){ col = 'crosswalks';
    const [a, b, c] = pts; let vx = b[0]-a[0], vy = b[1]-a[1]; const L = Math.hypot(vx, vy) || 1; vx /= L; vy /= L;
    const off = (c[0]-a[0]) * -vy + (c[1]-a[1]) * vx;
    e = {id: nextId(col), edge1:[a, b], edge2:[P(a[0] - vy*off, a[1] + vx*off), P(b[0] - vy*off, b[1] + vx*off)], style:'manual', source:'manual'}; }
  else if (S.mode === 'poly' && pts.length >= 3){ col = 'intersections'; e = {id: nextId(col), polygon:pts, lane_ids:[], crosswalk_ids:[], stop_line_ids:[], source:'manual'}; }
  else if (S.mode === 'lane' && pts.length >= 2){ col = 'lanes'; const w = parseFloat(prompt('lane width (m)', '3.5')) || 3.5;
    const c = resampleN(pts, Math.max(2, Math.ceil(arclen(pts).slice(-1)[0] / 0.5) + 1));
    e = {id: nextId(col), road:'manual', lane_type:'VEHICLE', direction:'manual', is_intersection:false, left_mark_type:'NONE', right_mark_type:'NONE',
      left_boundary: offsetLine(c, w/2), right_boundary: offsetLine(c, -w/2), centerline: c.map(p => P(p[0], p[1])), predecessors:[], successors:[],
      left_neighbor_id:null, right_neighbor_id:null, width_m:w, unmarked:true, source:'manual'}; }
  if (e){ begin([[col, e.id]]); els(col).push(e); select({col, id:e.id}); afterEdit(); status('created ' + col + ' ' + e.id); }
  draw();
}
function makeLaneBetween(){
  let [A, B] = S.lane2; S.lane2 = [];
  let a = A.pts.slice(), b = B.pts.slice();
  // trim both to the overlapping part: project end points
  const da = Math.hypot(a[0][0]-b[0][0], a[0][1]-b[0][1]) + Math.hypot(a[a.length-1][0]-b[b.length-1][0], a[a.length-1][1]-b[b.length-1][1]);
  const db = Math.hypot(a[0][0]-b[b.length-1][0], a[0][1]-b[b.length-1][1]) + Math.hypot(a[a.length-1][0]-b[0][0], a[a.length-1][1]-b[0][1]);
  if (db < da) b = b.reverse();
  const n = Math.max(a.length, b.length, 2); const L = resampleN(a, n), R = resampleN(b, n);
  // orient so that L is on the left of travel
  const t = [L[n-1][0]-L[0][0], L[n-1][1]-L[0][1]], v = [L[0][0]-R[0][0], L[0][1]-R[0][1]];
  let left = L, right = R; if (t[0]*v[1] - t[1]*v[0] < 0){ left = R; right = L; }
  const e = {id: nextId('lanes'), road:'manual', lane_type:'VEHICLE', direction:'manual', is_intersection:false, left_mark_type:'NONE', right_mark_type:'NONE',
    left_boundary:left.map(p => [p[0], p[1], p[2]]), right_boundary:right.map(p => [p[0], p[1], p[2]]), centerline:[], predecessors:[], successors:[],
    left_neighbor_id:null, right_neighbor_id:null, unmarked:false, source:'manual'};
  recomputeCenter(e); begin([['lanes', e.id]]); els('lanes').push(e); select({col:'lanes', id:e.id}); setMode('select'); afterEdit();
}
function toggleLink(a, b){
  if (a === b) return; const A = get('lanes', a), B = get('lanes', b); begin([['lanes', a], ['lanes', b]]);
  if (A.successors.includes(b)){ A.successors = A.successors.filter(x => x !== b); B.predecessors = B.predecessors.filter(x => x !== a); status(`unlinked L${a} → L${b}`); }
  else { A.successors.push(b); B.predecessors.push(a); status(`linked L${a} → L${b}`); }
  afterEdit();
}
function deleteSel(){
  if (!S.sel) return; const {col, id} = S.sel; const touched = [[col, id]];
  if (col === 'lanes') for (const l of els('lanes')) if (l.successors.includes(id) || l.predecessors.includes(id) || l.left_neighbor_id === id || l.right_neighbor_id === id) touched.push(['lanes', l.id]);
  if (col === 'lanes') for (const it of els('intersections')) if ((it.lane_ids || []).includes(id)) touched.push(['intersections', it.id]);
  begin(touched);
  const arr = els(col); arr.splice(arr.findIndex(e => e.id === id), 1);
  if (col === 'lanes'){ for (const l of els('lanes')){ l.successors = l.successors.filter(x => x !== id); l.predecessors = l.predecessors.filter(x => x !== id);
      if (l.left_neighbor_id === id) l.left_neighbor_id = null; if (l.right_neighbor_id === id) l.right_neighbor_id = null; }
    for (const it of els('intersections')) it.lane_ids = (it.lane_ids || []).filter(x => x !== id); }
  S.sel = null; afterEdit(); status(`deleted ${col} ${id}`);
}
function reverseLane(l){
  const L = l.left_boundary, R = l.right_boundary; l.left_boundary = R.slice().reverse(); l.right_boundary = L.slice().reverse();
  l.centerline = l.centerline.slice().reverse(); [l.predecessors, l.successors] = [l.successors, l.predecessors];
  [l.left_mark_type, l.right_mark_type] = [l.right_mark_type, l.left_mark_type]; [l.left_neighbor_id, l.right_neighbor_id] = [null, null];
}

// ------------------------------------------------------------------ properties panel
function field(lbl, html){ return `<div class="row"><span>${lbl}</span>${html}</div>`; }
function sel(name, opts, v){ return `<select data-f="${name}">${opts.map(o => `<option ${o === v ? 'selected' : ''}>${o}</option>`).join('')}</select>`; }
function renderProps(){
  const box = $('#props'); if (!S.sel){ box.innerHTML = '<span class="info">click an element</span>'; return; }
  const e = get(S.sel.col, S.sel.id); if (!e){ box.innerHTML = ''; return; }
  let h = `<div><b>${S.sel.col.replace('_', ' ')} ${e.id}</b> <span class="info">${e.source || ''}</span></div>`;
  if (S.sel.col === 'lane_lines'){
    h += field('kind', sel('kind', ['line','curb','parking'], e.kind)) + field('mark type', sel('mark_type', LINE_TYPES, e.mark_type))
      + field('virtual', `<input type="checkbox" data-f="virtual" ${e.virtual ? 'checked' : ''}>`);
  } else if (S.sel.col === 'lanes'){
    h += field('lane type', sel('lane_type', ['VEHICLE','BIKE','BUS','PARKING'], e.lane_type))
      + field('direction', `<input data-f="direction" value="${e.direction || ''}">`)
      + field('intersection', `<input type="checkbox" data-f="is_intersection" ${e.is_intersection ? 'checked' : ''}>`)
      + field('left mark', sel('left_mark_type', MARKS, e.left_mark_type)) + field('right mark', sel('right_mark_type', MARKS, e.right_mark_type))
      + field('predecessors', `<input data-f="predecessors" data-list="1" value="${e.predecessors.join(',')}">`)
      + field('successors', `<input data-f="successors" data-list="1" value="${e.successors.join(',')}">`)
      + field('left neighbour', `<input data-f="left_neighbor_id" data-num="1" value="${e.left_neighbor_id ?? ''}">`)
      + field('right neighbour', `<input data-f="right_neighbor_id" data-num="1" value="${e.right_neighbor_id ?? ''}">`);
    const w = e.left_boundary.length && e.right_boundary.length ? Math.hypot(e.left_boundary[0][0]-e.right_boundary[0][0], e.left_boundary[0][1]-e.right_boundary[0][1]) : 0;
    h += `<div class="info">start width ${w.toFixed(2)} m · ${e.centerline.length} pts · <span style="color:#69f0ae">succ</span>/<span style="color:#ffab40">pred</span> highlighted</div>`;
  } else if (S.sel.col === 'crosswalks'){
    h += field('style', `<input data-f="style" value="${e.style || ''}">`);
  } else if (S.sel.col === 'intersections'){
    h += field('connector lanes', `<input data-f="lane_ids" data-list="1" value="${(e.lane_ids || []).join(',')}">`);
  }
  h += field('reviewed', `<input type="checkbox" data-f="reviewed" ${e.reviewed ? 'checked' : ''}>`);
  h += field('note', `<input data-f="note" value="${(e.note || '').replace(/"/g, '&quot;')}">`);
  h += '<div class="btns">';
  if (S.sel.col === 'lanes') h += '<button data-a="center">centre (C)</button><button data-a="reverse">reverse (F)</button><button data-a="link">link → (L)</button>';
  if (S.sel.col !== 'crosswalks') h += '<button data-a="smooth">smooth (S)</button>';
  if (S.sel.col === 'lane_lines') h += '<button data-a="snap" title="move nearby lane-boundary vertices (within 0.6 m) onto this line">snap lane edges (G)</button>';
  if (S.sel.col === 'crosswalks') h += '<button data-a="swap">swap edges</button>';
  h += '<button data-a="view">camera view</button><button data-a="del">delete</button></div>';
  box.innerHTML = h;
  box.querySelectorAll('[data-f]').forEach(inp => inp.onchange = () => {
    begin([[S.sel.col, S.sel.id]]); const f = inp.dataset.f;
    if (inp.type === 'checkbox') e[f] = inp.checked;
    else if (inp.dataset.list) e[f] = inp.value.split(/[ ,]+/).filter(Boolean).map(Number);
    else if (inp.dataset.num) e[f] = inp.value === '' ? null : Number(inp.value);
    else e[f] = inp.value;
    if (S.sel.col === 'lane_lines' && (f === 'kind' || f === 'mark_type' || f === 'virtual'))   // next drawn line reuses this style
      S.lineStyle = {kind: e.kind, mark_type: e.mark_type, virtual: !!e.virtual};
    afterEdit(); });
  box.querySelectorAll('[data-a]').forEach(b => b.onclick = () => action(b.dataset.a));
}
function action(a){
  if (!S.sel) return; const e = get(S.sel.col, S.sel.id); if (!e) return;
  if (a === 'del') return deleteSel();
  if (a === 'view'){ const g = e[GEOM[S.sel.col][0]]; const p = g[Math.floor(g.length/2)]; return showView(p[0], p[1]); }
  if (a === 'link'){ setMode('link'); S.linkFrom = e.id; status('link: click the lane that follows L' + e.id); return; }
  if (a === 'snap' && S.sel.col === 'lane_lines'){
    const line = e.points, tol = 0.6, touched = [];
    for (const l of els('lanes')){ if (l.is_intersection) continue;
      for (const k of ['left_boundary', 'right_boundary']) if (l[k].some(p => polyDist(p, line)[0] < tol)) { touched.push(['lanes', l.id]); break; } }
    if (!touched.length){ status('no lane edges within 0.6 m of this line'); return; }
    begin(touched); let nv = 0;
    for (const [, id] of touched){ const l = get('lanes', id);
      for (const k of ['left_boundary', 'right_boundary']) l[k] = l[k].map(p => { const [d, i, t] = polyDist(p, line); if (d >= tol || i < 0) return p;
        const A = line[i], B = line[i+1]; nv++; return [+(A[0] + t*(B[0]-A[0])).toFixed(3), +(A[1] + t*(B[1]-A[1])).toFixed(3), p[2]]; });
      recomputeCenter(l); }
    afterEdit(); status(`snapped ${nv} lane-edge vertices of ${touched.length} lanes to line ${e.id}`); return; }
  begin([[S.sel.col, S.sel.id]]);
  if (a === 'center' && S.sel.col === 'lanes') recomputeCenter(e);
  if (a === 'reverse' && S.sel.col === 'lanes') reverseLane(e);
  if (a === 'smooth') for (const k of GEOM[S.sel.col]) if (k !== 'polygon' || e[k].length > 4) e[k] = smooth(e[k]);
  if (a === 'smooth' && S.sel.col === 'lanes') recomputeCenter(e);
  if (a === 'swap') [e.edge1, e.edge2] = [e.edge2, e.edge1];
  afterEdit();
}
function select(s){ S.sel = s; renderProps(); draw(); drawCam();
  if (s && $('#follow').checked){ const e = get(s.col, s.id); const g = e[GEOM[s.col][0]]; const p = g[Math.floor(g.length/2)]; showView(p[0], p[1]); } }

// ------------------------------------------------------------------ keyboard
window.addEventListener('keyup', ev => { if (ev.key === ' ') S.space = false; });
window.addEventListener('blur', () => { S.space = false; });
window.addEventListener('keydown', ev => {
  const t = ev.target;
  if ((t.tagName === 'INPUT' && t.type !== 'checkbox' && t.type !== 'range') || t.tagName === 'SELECT' || t.tagName === 'TEXTAREA') return;
  const k = ev.key;
  if (k === ' '){ ev.preventDefault(); if (t.blur) t.blur(); S.space = true; return; }   // hold Space + drag = pan
  const popPoint = () => { S.draw.pop(); draw(); status('mode: ' + S.mode + ' — ' + S.draw.length + ' point(s)'); };
  if (S.draw.length && ((ev.ctrlKey || ev.metaKey) && k === 'z' || k === 'Backspace' || k === 'Delete')){ ev.preventDefault(); popPoint(); return; }
  if ((ev.ctrlKey || ev.metaKey) && k === 'z'){ ev.preventDefault(); undo(); return; }
  if ((ev.ctrlKey || ev.metaKey) && (k === 'y' || (k === 'Z' && ev.shiftKey))){ ev.preventDefault(); redo(); return; }
  if ((ev.ctrlKey || ev.metaKey) && k === 's'){ ev.preventDefault(); save(); return; }
  if (k === 'Escape'){ setMode('select'); return; }
  if (k === 'Enter'){ finishDraw(); return; }
  if (k === 'Delete' || k === 'Backspace'){ deleteSel(); return; }
  if (k === 'v' || k === 'V') setMode('select');
  const modes = {'1':'line','2':'lane','3':'lane2','4':'xw','5':'stop','6':'poly'}; if (modes[k]) setMode(modes[k]);
  if (k === 'r' && S.sel){ const e = get(S.sel.col, S.sel.id); begin([[S.sel.col, S.sel.id]]); e.reviewed = !e.reviewed; afterEdit(); }
  if (k === 'c') action('center'); if (k === 'f') action('reverse'); if (k === 's') action('smooth');
  if (k === 'l' && S.sel && S.sel.col === 'lanes') action('link');
  if (k === 'g') action('snap');
  if (k === 'n') nextIssue(); if (k === '[') stepFrame(-1); if (k === ']') stepFrame(1);
});

// ------------------------------------------------------------------ camera panel
const cc = $('#cam'), cctx = cc.getContext('2d');
async function showView(x, y){
  const cam = $('#camsel').value; const r = await fetch(`/api/view?x=${x}&y=${y}&cam=${cam}`).then(r => r.json());
  if (!r.ok){ status('no camera frame sees this spot'); return; } setCam(r);
}
async function loadFrame(cam, k){ const r = await fetch(`/api/frame?cam=${cam}&k=${k}`).then(r => r.json()); if (r.ok) setCam(r); }
function setCam(r){
  S.cam = r; $('#kslider').value = r.key; $('#caminfo').textContent = `${r.cam}  t=${r.t.toFixed(2)}s  key ${r.key}`;
  const im = new Image(); im.onload = () => { S.camImg = im; drawCam(); }; im.src = r.img; draw();
}
function stepFrame(d){ if (!S.cam) return; const k = Math.max(0, Math.min(S.meta.keys.n - 1, S.cam.key + d * 4)); loadFrame(S.cam.cam, k); }
function projectPts(pts){
  const c = S.cam, T = c.T, K = c.K, [k1, k2, p1, p2, k3] = c.D; const out = [];
  for (const p of pts){
    const x = T[0][0]*p[0] + T[0][1]*p[1] + T[0][2]*(p[2]||0) + T[0][3];
    const y = T[1][0]*p[0] + T[1][1]*p[1] + T[1][2]*(p[2]||0) + T[1][3];
    const z = T[2][0]*p[0] + T[2][1]*p[1] + T[2][2]*(p[2]||0) + T[2][3];
    const n = Math.hypot(x, y, z);
    if (z < 1.0 || z / n < 0.3){ out.push(null); continue; }
    const a = x / z, b = y / z, r2 = a*a + b*b; if (r2 > 4){ out.push(null); continue; }
    const rad = 1 + k1*r2 + k2*r2*r2 + k3*r2*r2*r2;
    const xd = a*rad + 2*p1*a*b + p2*(r2 + 2*a*a), yd = b*rad + p1*(r2 + 2*b*b) + 2*p2*a*b;
    out.push([K[0][0]*xd + K[0][2], K[1][1]*yd + K[1][2]]);
  } return out;
}
function densify(pts, step){
  const out = []; for (let i = 0; i < pts.length; i++){ out.push(pts[i]); if (i === pts.length - 1) break;
    const a = pts[i], b = pts[i+1], d = Math.hypot(b[0]-a[0], b[1]-a[1]), n = Math.floor(d / step);
    for (let j = 1; j < n; j++){ const t = j / n; out.push([a[0]+t*(b[0]-a[0]), a[1]+t*(b[1]-a[1]), (a[2]||0)+t*((b[2]||0)-(a[2]||0))]); } }
  return out;
}
function drawCam(){
  cctx.setTransform(1,0,0,1,0,0); cctx.fillStyle = '#0d0f12'; cctx.fillRect(0, 0, cc.width, cc.height);
  if (!S.cam || !S.camImg) return;
  const c = S.cam, sc = Math.min(cc.width / c.W, cc.height / c.H), ox = (cc.width - c.W*sc)/2, oy = (cc.height - c.H*sc)/2;
  cctx.drawImage(S.camImg, ox, oy, c.W*sc, c.H*sc);
  if (!$('#camov').checked || !S.map) return;
  cctx.save(); cctx.beginPath(); cctx.rect(ox, oy, c.W*sc, c.H*sc); cctx.clip();
  const dpr = devicePixelRatio;
  const stroke = (pts, col, w, closed, dash) => {
    const d = densify(closed ? pts.concat([pts[0]]) : pts, 0.5), q = projectPts(d);
    cctx.strokeStyle = col; cctx.lineWidth = w*dpr; cctx.setLineDash(dash || []); cctx.beginPath(); let on = false;
    for (const p of q){ if (!p){ on = false; continue; } const X = ox + p[0]*sc, Y = oy + p[1]*sc; on ? cctx.lineTo(X, Y) : cctx.moveTo(X, Y); on = true; }
    cctx.stroke(); cctx.setLineDash([]);
  };
  if (S.show.lanes) for (const l of els('lanes')) stroke(l.centerline, l.is_intersection ? 'rgba(206,147,216,.8)' : 'rgba(105,240,174,.85)', 1.2, false, [6,5]);
  if (S.show.lines) for (const ln of els('lane_lines')){ const st = lineStyle(ln); stroke(ln.points, st.c, st.w * 0.9, false, st.dash); }
  if (S.show.xw){ for (const x of els('crosswalks')) stroke(xwPoly(x), '#e040fb', 2, true); for (const s of els('stop_lines')) stroke(s.points, '#ff1744', 3); }
  if (S.show.inter) for (const it of els('intersections')) stroke(it.polygon, 'rgba(66,165,245,.8)', 1, true, [5,4]);
  if (S.sel){ const e = get(S.sel.col, S.sel.id); if (e){ for (const k of GEOM[S.sel.col]) stroke(e[k], '#00e5ff', 3, S.sel.col === 'intersections');
    if (S.sel.col === 'crosswalks') stroke(xwPoly(e), '#00e5ff', 3, true); } }
  cctx.restore();
}
$('#kslider').oninput = () => loadFrame($('#camsel').value === 'auto' ? (S.cam ? S.cam.cam : S.meta.main_cam) : $('#camsel').value, +$('#kslider').value);
$('#kprev').onclick = () => stepFrame(-1); $('#knext').onclick = () => stepFrame(1);
$('#camsel').onchange = () => { if (S.cam && $('#camsel').value !== 'auto') loadFrame($('#camsel').value, S.cam.key); };
$('#camov').onchange = drawCam;

// ------------------------------------------------------------------ QA / save / export
async function runQA(){
  status('running QA…'); const r = await fetch('/api/qa', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify(S.map)}).then(r => r.json());
  S.issues = r.issues; S.issueIdx = -1; renderIssues(); draw();
  status(`QA: ${r.issues.filter(i => i.severity === 'error').length} errors, ${r.issues.filter(i => i.severity === 'warn').length} warnings`);
}
function renderIssues(){
  const inc = $('#showinfo').checked; const list = S.issues.filter(i => inc || i.severity !== 'info');
  $('#qasum').textContent = `(${list.length})`;
  $('#issues').innerHTML = list.map((i, n) => `<div data-n="${S.issues.indexOf(i)}"><span class="${i.severity}">${i.severity}</span> ${i.element} ${i.id}: ${i.message}</div>`).join('');
  $('#issues').querySelectorAll('div').forEach(d => d.onclick = () => gotoIssue(+d.dataset.n));
}
function gotoIssue(n){ const i = S.issues[n]; if (!i) return; S.issueIdx = n; S.view.cx = i.x; S.view.cy = i.y; S.view.scale = Math.max(S.view.scale, 25);
  const col = ISSUE_COL[i.element]; if (col && get(col, i.id)) select({col, id:i.id}); else draw(); status(`${i.severity}: ${i.element} ${i.id} — ${i.message}`); }
function nextIssue(){ const inc = $('#showinfo').checked; for (let k = 1; k <= S.issues.length; k++){ const n = (S.issueIdx + k) % S.issues.length;
  if (inc || S.issues[n].severity !== 'info'){ gotoIssue(n); return; } } }
$('#showinfo').onchange = () => { renderIssues(); draw(); };
async function save(){
  const r = await fetch('/api/map', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify(S.map)}).then(r => r.json());
  if (r.ok){ S.dirty = false; status('saved ' + r.saved + ' → ' + r.path); $('#src').textContent = 'source: hdmap_edit.json'; }
}
async function doExport(){
  await save(); const r = await fetch('/api/export', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify(S.map)}).then(r => r.json());
  status('exported: ' + JSON.stringify(r.counts) + ' → ' + r.files[0]);
}
$('#undo').onclick = undo; $('#redo').onclick = redo; $('#save').onclick = save; $('#qa').onclick = runQA; $('#export').onclick = doExport;
$('#reload').onclick = async () => { if (!confirm('Load the automatic labels? Unsaved edits in this tab are lost (hdmap_edit.json is untouched until you save).')) return; await loadMap('auto'); };
$('#helpbtn').onclick = () => { const h = $('#help'); h.style.display = h.style.display === 'block' ? 'none' : 'block'; };
document.querySelectorAll('[data-show]').forEach(c => c.onchange = () => { S.show[c.dataset.show] = c.checked; draw(); drawCam(); });
window.addEventListener('beforeunload', ev => { if (S.dirty){ ev.preventDefault(); ev.returnValue = ''; } });
function updateProgress(){
  let n = 0, r = 0; for (const col of Object.keys(GEOM)) for (const e of els(col)){ n++; if (e.reviewed) r++; }
  $('#progress').textContent = `reviewed ${r}/${n}` + (S.dirty ? '  · unsaved changes' : '');
}

// ------------------------------------------------------------------ boot
async function loadMap(src){
  S.map = await fetch('/api/map?src=' + src).then(r => r.json()); $('#src').textContent = 'source: ' + S.map._source; delete S.map._source;
  S.hist = []; S.fut = []; S.sel = null; S.dirty = false; renderProps(); updateProgress(); draw(); runQA();
}
(async function boot(){
  S.meta = await fetch('/api/meta').then(r => r.json());
  S.meta.layers.forEach(l => $('#layer').insertAdjacentHTML('beforeend', `<option>${l}</option>`)); $('#layer').value = 'paint';
  $('#layer').onchange = () => { S.layer = $('#layer').value; draw(); };
  $('#camsel').insertAdjacentHTML('beforeend', '<option>auto</option>'); S.meta.cams.forEach(c => $('#camsel').insertAdjacentHTML('beforeend', `<option>${c}</option>`));
  $('#kslider').max = S.meta.keys.n - 1;
  const buf = await fetch('/api/ground').then(r => r.arrayBuffer()); S.ground = new Float32Array(buf);
  const xy = S.meta.keys.xy; let mx = [1e9, -1e9], my = [1e9, -1e9]; for (const p of xy){ mx = [Math.min(mx[0], p[0]), Math.max(mx[1], p[0])]; my = [Math.min(my[0], p[1]), Math.max(my[1], p[1])]; }
  S.view.cx = (mx[0] + mx[1]) / 2; S.view.cy = (my[0] + my[1]) / 2;
  resize(); S.view.scale = Math.min(cv.width / (mx[1] - mx[0] + 60), cv.height / (my[1] - my[0] + 60));
  if (S.meta.name) document.title = `HD map: ${S.meta.name}`;
  if (!S.meta.cams.length) $('#camwrap').style.display = 'none';   // LiDAR-only rig: no camera panel
  await loadMap('edit'); if (S.meta.main_cam) loadFrame(S.meta.main_cam, Math.floor(S.meta.keys.n * 0.3));
  status('ready — press ? for help');
})();
window.addEventListener('resize', resize);
