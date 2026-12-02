"""The dashboard's single HTML page (served by ros_dashboard.py)."""

PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Track Fly live view</title>
<style>
  :root { --bg:#14171c; --panel:#1d2229; --line:#2c333d; --text:#e8ebef; --dim:#9aa4b1;
          --ok:#4cc38a; --warn:#f0b040; --bad:#ef5f5f; --accent:#6cc4ff; --want:#7fd4ff; --search:#e070d8; }
  * { box-sizing:border-box; }
  body { margin:0; background:var(--bg); color:var(--text);
         font:14px/1.45 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif; }
  header { padding:10px 16px; background:#3a2a10; color:#ffd58a; border-bottom:1px solid #6b4a14;
           font-weight:600; display:flex; gap:12px; flex-wrap:wrap; align-items:center; }
  header span.sub { font-weight:400; color:#e7c98f; }
  main { display:grid; grid-template-columns:minmax(0,1.25fr) minmax(0,1fr); gap:12px; padding:12px;
         max-width:1500px; margin:0 auto; }
  @media (max-width:900px) { main { grid-template-columns:minmax(0,1fr); } }
  section { background:var(--panel); border:1px solid var(--line); border-radius:8px; padding:12px;
            min-width:0; }
  h2 { margin:0 0 8px; font-size:12px; letter-spacing:.06em; text-transform:uppercase; color:var(--dim);
       font-weight:600; }
  img.view { width:100%; height:auto; display:block; border-radius:6px; background:#000; }
  #camera { cursor:crosshair; }
  .tiles { display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:8px; }
  @media (max-width:520px) { .tiles { grid-template-columns:repeat(2,minmax(0,1fr)); } }
  .tile { background:#161a20; border:1px solid var(--line); border-radius:6px; padding:8px 10px; }
  .tile .k { color:var(--dim); font-size:12px; }
  .tile .v { font-size:24px; font-variant-numeric:tabular-nums; font-weight:600; }
  .tile .u { color:var(--dim); font-size:12px; }
  .tile .w { color:var(--want); font-size:12px; font-variant-numeric:tabular-nums; min-height:1.2em; }
  .bar { height:6px; background:#0f1216; border-radius:3px; margin-top:6px; position:relative; overflow:hidden; }
  .bar i { position:absolute; top:0; bottom:0; background:var(--accent); }
  .bar b { position:absolute; top:0; bottom:0; border:1px dashed var(--want); }
  .state { font-size:20px; font-weight:700; margin:10px 0 2px; }
  .reason { color:var(--text); overflow-wrap:anywhere; }
  .chips { display:flex; flex-wrap:wrap; gap:6px; margin-top:8px; }
  .chip { border:1px solid var(--line); border-radius:999px; padding:2px 9px; font-size:12px; color:var(--dim); }
  .chip.warn { color:var(--warn); border-color:#6b5320; }
  .chip.bad { color:var(--bad); border-color:#6b2a2a; }
  table { width:100%; border-collapse:collapse; font-variant-numeric:tabular-nums; }
  td { padding:3px 0; border-bottom:1px solid var(--line); vertical-align:top; overflow-wrap:anywhere; }
  td:first-child { color:var(--dim); width:42%; padding-right:8px; }
  tr:last-child td { border-bottom:0; }
  .ok { color:var(--ok); } .warn { color:var(--warn); } .bad { color:var(--bad); } .dim { color:var(--dim); }
  .search { color:var(--search); }
  .hint { color:var(--dim); font-size:12px; margin-top:6px; min-height:1.4em; }
  .stack { display:grid; gap:12px; align-content:start; min-width:0; }
  .intent { display:grid; grid-template-columns:minmax(0,300px) minmax(0,1fr); gap:12px; align-items:start; }
  @media (max-width:640px) { .intent { grid-template-columns:minmax(0,1fr); } }
  canvas#compass { width:100%; max-width:300px; aspect-ratio:1; display:block; background:#11151a;
                   border:1px solid var(--line); border-radius:6px; }
  .headline { font-size:19px; font-weight:700; line-height:1.3; margin:0 0 6px; overflow-wrap:anywhere; }
  ol.steps { margin:6px 0 0; padding-left:20px; }
  ol.steps li { margin:3px 0; }
  .legend { color:var(--dim); font-size:12px; margin-top:6px; }
  .legend span { white-space:nowrap; margin-right:10px; }
  .sw { display:inline-block; width:18px; height:0; vertical-align:middle; margin-right:4px; }
</style>
</head>
<body>
<header>SHADOW MODE <span class="sub">Commands are computed and displayed. Nothing is sent to the autopilot.</span>
  <span class="sub" id="conn"></span></header>
<main>
  <div class="stack">
    <section>
      <h2>Camera, detections and tracking</h2>
      <img class="view" id="camera" src="/camera.mjpg" alt="camera with detections">
      <div class="hint" id="selectmsg">Click a person in the image to select who to follow. People seen only in part
        can be selected as soon as their box shows a range.</div>
    </section>
    <section>
      <h2>What the drone would do to reach the person (not sent)</h2>
      <div class="intent">
        <div>
          <canvas id="compass" width="600" height="600" aria-label="drone-centred view of the intended motion"></canvas>
          <div class="legend">
            <span><i class="sw" style="border-top:3px solid #4cc38a"></i>allowed now</span>
            <span><i class="sw" style="border-top:3px dashed #7fd4ff"></i>wanted</span>
            <span><i class="sw" style="border-top:2px solid #ffd27a"></i>route / goal</span>
          </div>
        </div>
        <div>
          <div class="headline" id="headline">waiting for the follower</div>
          <ol class="steps" id="steps"></ol>
          <div class="chips" id="blocked"></div>
          <div class="hint" id="eta"></div>
        </div>
      </div>
    </section>
    <section>
      <h2>Proposed command (not sent)</h2>
      <div class="tiles">
        <div class="tile"><div class="k">Forward</div><div class="v" id="c_fwd">–</div><div class="u">m/s</div><div class="w" id="w_fwd"></div><div class="bar"><b id="g_fwd"></b><i id="b_fwd"></i></div></div>
        <div class="tile"><div class="k">Left</div><div class="v" id="c_left">–</div><div class="u">m/s</div><div class="w" id="w_left"></div><div class="bar"><b id="g_left"></b><i id="b_left"></i></div></div>
        <div class="tile"><div class="k">Up</div><div class="v" id="c_up">–</div><div class="u">m/s</div><div class="w" id="w_up"></div><div class="bar"><b id="g_up"></b><i id="b_up"></i></div></div>
        <div class="tile"><div class="k">Yaw rate</div><div class="v" id="c_yaw">–</div><div class="u">deg/s (+ left)</div><div class="w" id="w_yaw"></div><div class="bar"><b id="g_yaw"></b><i id="b_yaw"></i></div></div>
      </div>
      <div class="state" id="state">waiting for the follower</div>
      <div class="reason" id="reason"></div>
      <div class="chips" id="chips"></div>
    </section>
  </div>
  <div class="stack">
    <section>
      <h2>Map: vehicle, person, route</h2>
      <img class="view" id="map" src="/map.mjpg" alt="top-down map">
      <div class="hint">White: vehicle and heading. Teal lines: camera view. Green/amber dot: person. Red ring: keep-out.
        Green ring: stand-off. Orange: checked route. Dashed yellow: wanted goal not yet checked against obstacles.
        Yellow arrow: proposed velocity.
        Magenta: search area, search focus (x), LiDAR person shapes (squares) and sweep. Orange x and line: exit point and
        predicted path. Red cells: obstacles. Dark: not observed.</div>
    </section>
    <section><h2>Person</h2><table id="person"></table></section>
    <section><h2>Vehicle (autopilot telemetry)</h2><table id="vehicle"></table></section>
    <section><h2>Sensors and timing</h2><table id="health"></table></section>
    <section><h2>LiDAR odometry (FAST-LIO2)</h2><table id="lio"></table></section>
    <section><h2>Lab console</h2><table id="console"></table></section>
  </div>
</main>
<script>
const $ = id => document.getElementById(id);
const f = (v, d=2) => (v === null || v === undefined || Number.isNaN(v)) ? '–' : Number(v).toFixed(d);
const cls = (ok, warn) => ok ? 'ok' : (warn ? 'warn' : 'bad');
const esc = t => String(t).replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
function rows(el, items) {
  el.innerHTML = items.map(([k, v, c]) => `<tr><td>${esc(k)}</td><td class="${c||''}">${esc(v)}</td></tr>`).join('');
}
function bar(el, value, limit) {
  const r = Math.max(-1, Math.min(1, (value || 0)/limit));
  el.style.left = (r >= 0 ? 50 : 50 + 50*r) + '%';
  el.style.width = Math.abs(50*r) + '%';
}
function rate(r) {
  if (!r || r.hz === null) return ['no data', 'bad'];
  return [f(r.hz, 1) + ' Hz', 'ok'];
}
const RANGE = {feet:'feet on the ground', lidar:'LiDAR', 'lidar+feet':'LiDAR and feet', head:'head height (person partly visible)',
               height:'apparent height', size:'apparent width (person partly visible)', 'head+size':'head height and width',
               'height+size':'apparent height and width', depth:'depth camera'};
const CAUSE = {out_of_view:'walked out of the camera view', occluded:'went behind an obstacle',
               too_far:'too far away to detect', in_view_undetected:'in view but not detected'};

function drawCompass(sh) {
  const c = $('compass'), g = c.getContext('2d');
  const W = c.width, H = c.height, cx = W/2, cy = H/2, R = W*0.46;
  g.clearRect(0, 0, W, H);
  g.font = '22px system-ui, sans-serif';
  if (!sh || !sh.pose) {
    g.fillStyle = '#9aa4b1'; g.textAlign = 'center';
    g.fillText(sh ? 'no vehicle pose' : 'follower not running', cx, cy); return;
  }
  const it = sh.intent || {}, pose = sh.pose, yaw = pose.yaw_rad;
  const body = (x, y) => { const dx = x - pose.x, dy = y - pose.y;
    return [Math.cos(yaw)*dx + Math.sin(yaw)*dy, -Math.sin(yaw)*dx + Math.cos(yaw)*dy]; };
  const pts = [];
  const focus = it.focus && it.focus.xy ? body(it.focus.xy[0], it.focus.xy[1]) : null;
  const goal = it.goal && it.goal.xy ? body(it.goal.xy[0], it.goal.xy[1]) : null;
  if (focus) pts.push(focus); if (goal) pts.push(goal);
  let span = 6; for (const p of pts) span = Math.max(span, Math.hypot(p[0], p[1])*1.15);
  span = Math.min(span, 30);
  const s = R/span;
  const P = ([fw, lf]) => [cx - lf*s, cy - fw*s];
  const ang = th => -Math.PI/2 - th;              // body angle (left +) -> canvas angle
  // rings every 2 m (or 5 m when far)
  const step = span > 14 ? 5 : 2;
  g.strokeStyle = '#2c333d'; g.lineWidth = 1; g.fillStyle = '#6b7480'; g.textAlign = 'left';
  for (let r = step; r <= span; r += step) {
    g.beginPath(); g.arc(cx, cy, r*s, 0, 2*Math.PI); g.stroke();
    g.fillText(r + ' m', cx + 4, cy - r*s + 20);
  }
  // camera field of view
  const cam = sh.camera || {}, half = (cam.hfov_deg || 56)*Math.PI/360, off = (cam.yaw_offset_deg || 0)*Math.PI/180;
  g.fillStyle = 'rgba(200,200,200,0.08)'; g.beginPath(); g.moveTo(cx, cy);
  g.arc(cx, cy, R, ang(off + half), ang(off - half)); g.closePath(); g.fill();
  g.strokeStyle = 'rgba(200,200,200,0.35)'; g.stroke();
  // search area and LiDAR shapes
  const se = sh.search;
  if (se && se.center_xy && se.radius_m) {
    const p = P(body(se.center_xy[0], se.center_xy[1]));
    g.strokeStyle = '#e070d8'; g.lineWidth = 2; g.setLineDash([8, 6]);
    g.beginPath(); g.arc(p[0], p[1], se.radius_m*s, 0, 2*Math.PI); g.stroke(); g.setLineDash([]);
  }
  for (const q of (sh.lidar_shapes || [])) {
    const p = P(body(q[0], q[1])); g.strokeStyle = '#ff40ff'; g.lineWidth = 3; g.strokeRect(p[0]-8, p[1]-8, 16, 16);
  }
  // route or straight goal
  if (it.goal && it.goal.route && it.goal.route.length > 1) {
    g.strokeStyle = '#ffd27a'; g.lineWidth = 3; g.setLineDash(it.goal.checked ? [] : [10, 8]);
    g.beginPath(); it.goal.route.forEach((q, i) => { const p = P(body(q[0], q[1]));
      if (i) g.lineTo(p[0], p[1]); else g.moveTo(p[0], p[1]); }); g.stroke(); g.setLineDash([]);
  }
  if (goal) { const p = P(goal); g.strokeStyle = '#ffd27a'; g.lineWidth = 3;
    g.beginPath(); g.arc(p[0], p[1], 10, 0, 2*Math.PI); g.stroke(); }
  // person / focus
  if (focus) {
    const p = P(focus), kind = (it.focus && it.focus.kind) || '';
    const colour = kind === 'person' ? '#4cc38a' : (sh.state === 'SEARCH' ? '#e070d8' : '#f0b040');
    g.fillStyle = colour; g.beginPath(); g.arc(p[0], p[1], 11, 0, 2*Math.PI); g.fill();
    g.fillStyle = '#e8ebef'; g.textAlign = 'center'; g.fillText(kind || 'person', p[0], p[1] - 18);
    const ko = (sh.limits_config || {}).person_keepout_m;
    if (ko && sh.state !== 'SEARCH') { g.strokeStyle = 'rgba(239,95,95,0.7)'; g.lineWidth = 1;
      g.beginPath(); g.arc(p[0], p[1], ko*s, 0, 2*Math.PI); g.stroke(); }
  }
  // velocities: 1 m/s = 0.35 R
  const vs = 0.35*R;
  const arrow = (fw, lf, colour, dashed) => {
    const len = Math.hypot(fw, lf); if (len < 0.02) return;
    const tx = cx - lf*vs, ty = cy - fw*vs;
    g.strokeStyle = colour; g.fillStyle = colour; g.lineWidth = 5; g.setLineDash(dashed ? [10, 8] : []);
    g.beginPath(); g.moveTo(cx, cy); g.lineTo(tx, ty); g.stroke(); g.setLineDash([]);
    const a = Math.atan2(ty - cy, tx - cx);
    g.beginPath(); g.moveTo(tx, ty); g.lineTo(tx - 16*Math.cos(a - 0.45), ty - 16*Math.sin(a - 0.45));
    g.lineTo(tx - 16*Math.cos(a + 0.45), ty - 16*Math.sin(a + 0.45)); g.closePath(); g.fill();
  };
  if (it.wanted) arrow(it.wanted.forward_m_s, it.wanted.left_m_s, '#7fd4ff', true);
  if (it.allowed) arrow(it.allowed.forward_m_s, it.allowed.left_m_s, '#4cc38a', false);
  // turn arc
  if (it.turn_deg !== undefined && it.turn_deg !== null && Math.abs(it.turn_deg) >= 5 &&
      sh.state !== 'INHIBIT' && sh.state !== 'NO_TARGET') {
    const t = it.turn_deg*Math.PI/180, r = 70;
    g.strokeStyle = '#50ffb4'; g.fillStyle = '#50ffb4'; g.lineWidth = 5;
    g.beginPath(); g.arc(cx, cy, r, ang(0), ang(t), t > 0); g.stroke();
    const ex = cx + r*Math.cos(ang(t)), ey = cy + r*Math.sin(ang(t));
    g.beginPath(); g.arc(ex, ey, 8, 0, 2*Math.PI); g.fill();
    g.font = 'bold 24px system-ui, sans-serif'; g.textAlign = 'center';
    g.fillText((t > 0 ? 'turn left ' : 'turn right ') + Math.abs(it.turn_deg).toFixed(0) + '°', cx, cy + r + 40);
    g.font = '22px system-ui, sans-serif';
  }
  // the drone, nose up
  g.fillStyle = '#ffffff'; g.beginPath(); g.moveTo(cx, cy - 20); g.lineTo(cx + 13, cy + 14);
  g.lineTo(cx, cy + 7); g.lineTo(cx - 13, cy + 14); g.closePath(); g.fill();
  g.fillStyle = '#9aa4b1'; g.textAlign = 'center'; g.fillText('front', cx, 26);
}

async function tick() {
  let s;
  try { s = await (await fetch('/state.json', {cache:'no-store'})).json(); $('conn').textContent = ''; }
  catch (e) { $('conn').textContent = 'dashboard connection lost'; return; }
  const sh = s.shadow_status && s.shadow_status.age_s < 1.5 ? s.shadow_status : null;
  const it = sh && sh.intent ? sh.intent : null;
  const lim = sh ? sh.limits_config : {max_speed_m_s: 1.2, max_yaw_rate_rad_s: 0.8, max_vertical_speed_m_s: 0.5};
  const ylim = lim.max_yaw_rate_rad_s || 0.8, vlim = lim.max_vertical_speed_m_s || 0.5;
  if (sh) {
    const c = sh.command;
    $('c_fwd').textContent = f(c.forward_m_s); $('c_left').textContent = f(c.left_m_s);
    $('c_up').textContent = f(c.up_m_s); $('c_yaw').textContent = f(c.yaw_rate_rad_s*57.2958, 0);
    bar($('b_fwd'), c.forward_m_s, lim.max_speed_m_s); bar($('b_left'), c.left_m_s, lim.max_speed_m_s);
    bar($('b_up'), c.up_m_s, vlim); bar($('b_yaw'), c.yaw_rate_rad_s, ylim);
    const w = it && it.wanted;
    const wants = (id, gid, v, allowed, limit, scale, d) => {
      if (w && Math.abs(v - allowed) > 1e-3) { $(id).textContent = 'wants ' + f(v*scale, d); bar($(gid), v, limit); }
      else { $(id).textContent = ''; bar($(gid), 0, 1); }
    };
    wants('w_fwd', 'g_fwd', w ? w.forward_m_s : 0, c.forward_m_s, lim.max_speed_m_s, 1, 2);
    wants('w_left', 'g_left', w ? w.left_m_s : 0, c.left_m_s, lim.max_speed_m_s, 1, 2);
    wants('w_up', 'g_up', w ? w.up_m_s : 0, c.up_m_s, vlim, 1, 2);
    wants('w_yaw', 'g_yaw', w ? w.yaw_rate_rad_s : 0, c.yaw_rate_rad_s, ylim, 57.2958, 0);
    $('state').textContent = sh.state.replace('_', ' ');
    $('state').className = 'state ' + ({FOLLOW:'ok', AT_VIEWPOINT:'ok', RETREAT:'warn', HOLD:'warn',
                                         SEARCH:'search', NO_TARGET:'dim', INHIBIT:'bad'}[sh.state] || '');
    $('reason').textContent = sh.reason;
    const chips = sh.limits.map(l => `<span class="chip warn">limited by ${esc(l)}</span>`)
      .concat(sh.live_blockers.map(b => `<span class="chip">a live system would wait: ${esc(b)}</span>`));
    $('chips').innerHTML = chips.join('');
  } else {
    for (const id of ['c_fwd','c_left','c_up','c_yaw']) $(id).textContent = '–';
    for (const id of ['w_fwd','w_left','w_up','w_yaw']) $(id).textContent = '';
    $('state').textContent = 'follower not running'; $('state').className = 'state dim';
    $('reason').textContent = ''; $('chips').innerHTML = '';
  }
  // what the drone would do
  if (it) {
    $('headline').textContent = it.headline || '';
    $('steps').innerHTML = (it.steps || []).map(x => `<li>${esc(x)}</li>`).join('');
    const blocked = (it.blocked_by || []).filter(b => !b.startsWith('limited by'));
    const limited = (it.blocked_by || []).filter(b => b.startsWith('limited by'));
    $('blocked').innerHTML = blocked.map(b => `<span class="chip bad">not allowed now: ${esc(b)}</span>`)
      .concat(limited.map(b => `<span class="chip warn">${esc(b)}</span>`)).join('');
    const bits = [];
    if (it.move && it.move.distance_m !== undefined) bits.push(f(it.move.distance_m, 1) + ' m to go');
    if (it.eta_s !== undefined && it.eta_s !== null) bits.push('about ' + f(it.eta_s, 0) + ' s at the speed limit');
    if (it.goal) bits.push('goal: ' + it.goal.source);
    $('eta').textContent = bits.join(' · ');
  } else {
    $('headline').textContent = sh ? '' : 'follower not running';
    $('steps').innerHTML = ''; $('blocked').innerHTML = ''; $('eta').textContent = '';
  }
  drawCompass(sh);
  const t = s.tracker, p = sh && sh.person, d = sh ? sh.details : {};
  const loss = sh && sh.loss, se = sh && sh.search, sup = (sh && sh.tracker_support) || {};
  const personRows = [
    ['Tracking', t ? (t.selected ? t.status : 'nobody selected') : 'tracker not running',
       t && t.selected ? cls(t.status === 'tracking', t.status === 'predicted') : 'dim'],
    ['People in view', s.candidates, s.candidates ? '' : 'dim'],
    ['Range of the person from', s.target_range_source ? (RANGE[s.target_range_source] || s.target_range_source) :
       (t && t.selected ? 'not ranged in the latest image' : '–'), s.target_range_source === 'lidar' || s.target_range_source === 'lidar+feet' ? 'ok' : ''],
    ['Distance to person', p && d.gap_m !== undefined ? f(d.gap_m, 1) + ' m (target ' + f(sh.standoff_now_m || sh.limits_config.standoff_m, 1) + ' m)' : '–'],
    ['Position uncertainty', p ? '± ' + f(p.sigma_m, 2) + ' m' : '–'],
    ['Person speed', p ? f(Math.hypot(p.velocity[0], p.velocity[1]), 2) + ' m/s' : '–'],
  ];
  if (loss) personRows.push(['Why not seen', (CAUSE[loss.cause] || loss.cause) + ' (' + f(loss.elapsed_s, 1) + ' s ago)', 'warn']);
  if (se) personRows.push(['Search', se.step.replace('_', ' ') + ': ' + se.text, 'search'],
                          ['Search time left', f(se.time_left_s, 0) + ' s (radius ' + f(se.radius_m, 1) + ' m)', 'search']);
  if (sh && sh.lidar_shapes && sh.lidar_shapes.length)
    personRows.push(['LiDAR person shapes', sh.lidar_shapes.length + ' near ' + (sh.lidar_shape_purpose === 'search' ? 'the search area' : 'the prediction'), '']);
  if (sup.lidar_updates) personRows.push(['LiDAR position updates', sup.lidar_updates + ' (' + (sup.lidar_note || '') + ')', 'dim']);
  if (sup.bearing_updates) personRows.push(['Direction-only updates', String(sup.bearing_updates), 'dim']);
  personRows.push(['Tracker note', t && t.reason ? t.reason : '–', 'dim']);
  rows($('person'), personRows);
  const v = s.vehicle_status && s.vehicle_status.age_s < 2 ? s.vehicle_status : null;
  const pose = sh && sh.pose;
  rows($('vehicle'), v ? [
    ['Link', v.source === 'bench' ? 'bench stand-in (no autopilot)' : v.source === 'lio' ?
       'LiDAR odometry is the vehicle pose (no autopilot telemetry)' : (v.link.connected ? 'connected' : 'not connected'),
       v.source === 'bench' || v.source === 'lio' ? 'warn' : cls(v.link.connected)],
    ['Mode / armed', (v.mode || '–') + ' / ' + (v.armed === null ? '–' : (v.armed ? 'ARMED' : 'disarmed')),
       v.armed ? 'warn' : ''],
    ['Battery', v.battery ? f(v.battery.voltage_v, 1) + ' V' + (v.battery.fraction !== null ? ', ' + f(100*v.battery.fraction, 0) + '%' : '') : '–'],
    ['Pose', v.odometry.healthy ? 'healthy, ' + f(v.odometry.rate_hz, 0) + ' Hz' : (v.reasons[0] || 'not healthy'),
       cls(v.odometry.healthy)],
    ['Position x, y, z', pose ? f(pose.x, 1) + ', ' + f(pose.y, 1) + ', ' + f(pose.z, 1) + ' m' : '–'],
    ['Height above ground', pose && pose.height_above_ground_m !== null && pose.height_above_ground_m !== undefined ?
       f(pose.height_above_ground_m, 2) + ' m (LiDAR ground)' : 'unknown: ground assumed at z = 0', pose && pose.height_above_ground_m !== null && pose.height_above_ground_m !== undefined ? '' : 'dim'],
    ['Speed / heading', pose ? f(pose.speed_m_s, 2) + ' m/s / ' + f(pose.yaw_rad*57.2958, 0) + '°' : '–'],
    ['Problems', v.reasons.length ? v.reasons.join('; ') : 'none', v.reasons.length ? 'warn' : 'ok'],
  ] : [['Autopilot telemetry', 'no data', 'bad']]);
  const cam = s.camera_status, lid = s.lidar_status, st = sh ? sh.stats : {};
  const r = s.rates;
  rows($('health'), [
    ['Camera', ...rate(r.camera)],
    ['Detector', ...rate(r.detector)],
    ['Range estimates', ...rate(r.measurements)],
    ['Tracker', ...rate(r.tracker)],
    ['LiDAR', lid && lid.age_s < 2 ? (lid.streaming ? f(lid.rate_hz, 1) + ' Hz, ' + lid.points_out + ' pts, clock: ' + lid.stamp_source +
       (lid.deskew && lid.deskew !== 'on' ? ', motion compensation: ' + lid.deskew : '') : 'not streaming') : 'no data',
       lid && lid.age_s < 2 && lid.streaming ? (lid.deskew && lid.deskew !== 'on' && lid.deskew !== 'off' ? 'warn' : 'ok') : 'bad'],
    ['Map update', sh && st.map_ms !== null && st.map_ms !== undefined ? f(st.map_ms, 1) + ' ms' : '–'],
    ['Route planning', sh && st.plan_ms !== null && st.plan_ms !== undefined ? f(st.plan_ms, 1) + ' ms' : '–'],
    ['Follower', ...rate(r.shadow)],
    ['Camera view', sh && sh.camera ? f(sh.camera.hfov_deg, 0) + '° across (' + sh.camera.hfov_source + ')' : '–'],
    ['Camera source', cam && cam.age_s < 3 ? cam.source + (cam.calibrated === false ? ' (uncalibrated: ranges are indicative only)' : '') + (cam.last_error && !cam.streaming ? ': ' + cam.last_error : '') : '–',
       cam && cam.calibrated === false ? 'warn' : ''],
  ]);
  const lio = s.lio_status && s.lio_status.age_s < 3 ? s.lio_status : null;
  const deg = x => f(x*57.2958, 1) + '°';
  const lioRows = [];
  if (lio) {
    const fl = lio.fast_lio || {}, ref = lio.reference, an = lio.anchor, po = lio.pose;
    lioRows.push(['Role', lio.mode === 'primary' ? 'the vehicle pose (no GPS needed)' :
                    'runs beside the autopilot pose (compared, not used)', lio.mode === 'primary' ? 'warn' : 'dim'],
                 ['State', lio.healthy ? 'healthy, ' + f(fl.rate_hz, 1) + ' scans/s, pose at ' +
                    f(lio.output.rate_hz, 0) + ' Hz' : (lio.reasons[0] || 'not healthy'), cls(lio.healthy)]);
    if (ref) lioRows.push(
      ['Against the autopilot', f(ref.horizontal_m, 2) + ' m level, ' + f(ref.vertical_m, 2) + ' m up, heading ' + deg(ref.yaw_rad) +
         ' after ' + f(ref.path_m, 1) + ' m flown', ref.horizontal_m > 2 ? 'warn' : ''],
      ['Largest difference', f(ref.max_horizontal_m, 2) + ' m level, ' + f(ref.max_vertical_m, 2) + ' m up, ' + deg(ref.max_yaw_rad), 'dim']);
    if (lio.last_reference_jump) lioRows.push(['Autopilot jumps seen', lio.reference_reanchors + ' (last: ' +
      f(lio.last_reference_jump.horizontal_m, 2) + ' m, which the LiDAR odometry did not follow)', 'warn']);
    if (po) lioRows.push(['Position x, y, z', f(po.position[0], 1) + ', ' + f(po.position[1], 1) + ', ' + f(po.position[2], 1) +
      ' m, heading ' + f(po.yaw_rad*57.2958, 0) + '°, ' + f(po.speed_m_s, 2) + ' m/s']);
    lioRows.push(['Scan matching', fl.effective_points !== null && fl.effective_points !== undefined ?
        fl.effective_points + ' of ' + fl.down_points + ' points matched, residual ' + f(fl.residual_mean*100, 1) + ' cm, ' +
        f(fl.process_ms, 1) + ' ms per scan, answer ' + f(fl.answer_delay_s*1000, 0) + ' ms after the scan' : '–'],
      ['Weakest direction', fl.constraint_points !== null && fl.constraint_points !== undefined ?
        f(fl.constraint_points, 0) + ' matched points hold the position along it' +
        (fl.unconstrained_scans ? ' (unconstrained for ' + f(fl.unconstrained_scans/10, 0) + ' s so far)' : '') : '–',
        fl.constraint_points !== null && fl.constraint_points < 3 ? 'bad' : (fl.unconstrained_scans || fl.constraint_points < 20 ? 'warn' : '')],
      ['Frame', an ? 'anchored on ' + (an.source === 'reference' ? 'the autopilot pose' : 'the configured start pose') +
        ' ' + f(an.age_s, 0) + ' s ago; levelling corrected by ' + (fl.levelling_correction_rad !== null ? deg(fl.levelling_correction_rad) : '–') :
        'not anchored yet', an ? '' : 'warn'],
      ['Clock', lio.clock.source === 'sensor' ? 'LiDAR stamps are in the host clock' : lio.clock.source === 'arrival' ?
        'LiDAR clock is not synchronised: offset ' + f(lio.clock.offset_s, 3) + ' s applied' : '–', lio.clock.source === 'arrival' ? 'warn' : 'dim']);
    if (lio.reasons.length > 1) lioRows.push(['Problems', lio.reasons.join('; '), 'warn']);
    if (lio.notes.length) lioRows.push(['Notes', lio.notes.join('; '), 'dim']);
    if (lio.restarts) lioRows.push(['Restarts', String(lio.restarts), 'warn']);
  } else lioRows.push(['LiDAR odometry', 'not running (launch with lio:=shadow, or vehicle:=lio)', 'dim']);
  rows($('lio'), lioRows);
  const con = s.console_status && s.console_status.age_s < 3 ? s.console_status : null;
  const rep = s.replay_status && s.replay_status.age_s < 3 ? s.replay_status : null;
  const level = {ok: 'ok', warn: 'warn', fail: 'bad', info: 'dim'};
  const consoleRows = con ? [[con.mode === 'replay' ? 'Replay of a recording' : 'Live console',
                              con.ns, con.mode === 'replay' ? 'warn' : '']]
      .concat(con.checks.map(c => [c.check, c.detail, level[c.level]])) :
    [['Console link', 'not watched (launch with console:=live or console:=replay)', 'dim']];
  if (rep) consoleRows.splice(1, 0, ['Recording', rep.bag.split('/').filter(Boolean).pop() + ': ' + rep.state +
      ', ' + f(rep.position_s, 1) + ' s' + (rep.duration_s ? ' of ' + f(rep.duration_s, 1) + ' s' : '') +
      ', loop ' + (rep.loop + 1) + (rep.error ? ' (' + rep.error + ')' : ''),
      rep.state === 'playing' ? 'ok' : (rep.state === 'starting' ? 'warn' : 'bad')]);
  rows($('console'), consoleRows);
  if (s.select_message) $('selectmsg').textContent = s.select_message;
}
$('camera').addEventListener('click', async ev => {
  const img = ev.currentTarget, box = img.getBoundingClientRect();
  const x = (ev.clientX - box.left)*img.naturalWidth/box.width;
  const y = (ev.clientY - box.top)*img.naturalHeight/box.height;
  try {
    const res = await fetch('/select', {method:'POST', headers:{'Content-Type':'application/json'},
                                        body: JSON.stringify({x, y})});
    $('selectmsg').textContent = (await res.json()).message;
  } catch (e) { $('selectmsg').textContent = 'selection request failed'; }
});
setInterval(tick, 200); tick();
</script>
</body>
</html>
"""
