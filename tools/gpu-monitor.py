#!/usr/bin/env python3
"""gpu-monitor: web UI for GPU/CPU/RAM stats + live Strata prefill/decode, kestrel-styled."""
import json
import glob
import os
import re
import subprocess
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote

PORT = 8090
QUERY = "index,name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,power.limit"
LOG_SERVE = "/mnt/nvme/tesla-m10-llm/logs/serve-server.log"
LOG_SERVE_GLOB = "/mnt/nvme/tesla-m10-llm/logs/serve-server*.log"
LOG_SERVE_NC_GLOB = "/mnt/nvme/tesla-m10-llm/logs/serve-server-nc-*.log"
LOG_ENGINE = "/mnt/nvme/tesla-m10-llm/logs/strata-serve-engine.log"

# Media instances (sd-server@N.service on M10 die N). Model kinds are data,
# not code: media-types.json maps model name -> kind (image/video/audio/...).
MEDIA_TYPES_FILE = "/mnt/nvme/tesla-m10-llm/media-types.json"
MEDIA_SELECTION_FILE = "/mnt/nvme/tesla-m10-llm/sd-model-selection.json"
MEDIA_DEFAULT_MODEL = "sd-turbo"
MEDIA_DEFAULT_TYPE = "image"
MEDIA_PORT_BASE = 8085
MEDIA_PUBLIC_HOST = "192.168.1.183"

HTML = """<!doctype html>
<html><head><meta charset="utf-8"><title>strata monitor</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
 :root { --bg:#171315; --coral:#EA6666; --terra:#EA966C; --white:#F6F2EF; --gray:#767074; --track:#403B3F; --dark:#111; }
 body { background:var(--bg); color:var(--white); font-family:Consolas,monospace; margin:2rem; }
 .card { border:1px solid var(--track); border-radius:6px; padding:1rem 1.25rem; max-width:960px; margin-bottom:1.5rem; }
 .card h2 { color:var(--coral); font-size:.85rem; letter-spacing:.15em; text-transform:uppercase; margin:0 0 .8rem; font-weight:600; }
 table { border-collapse:collapse; width:100%; table-layout:fixed; }
 th,td { padding:.35rem .5rem; text-align:left; border-bottom:1px solid #2a2528; white-space:nowrap; overflow:hidden; }
 th { color:var(--gray); font-weight:600; font-size:.75rem; text-transform:uppercase; letter-spacing:.08em; }
 td.num, th.num { text-align:right; font-variant-numeric:tabular-nums; }
 .val { display:inline-block; min-width:9ch; text-align:right; font-variant-numeric:tabular-nums; }
 .bar { color:var(--coral); letter-spacing:-1px; }
 .bar .track { color:var(--track); }
 .bar.terra { color:var(--terra); }
 .bar.gray { color:var(--gray); }
 .k { color:var(--gray); } .v { color:var(--white); }
 .live { color:var(--coral); }
 .badge { display:inline-block; min-width:6ch; text-align:center; border-radius:3px; padding:0 .4em; margin-right:.6em; }
 .badge.text { background:#2b2629; color:var(--terra); }
 .badge.think { background:#2b2629; color:#F2B084; }
 .spin { color:var(--coral); display:inline-block; width:1.2em; }
 .err { color:#EE5656; }
 .term { background:#0d0b0c; border:1px solid var(--track); border-radius:4px; padding:.5rem .7rem; margin-top:.7rem; max-height:16rem; overflow-y:auto; font-size:.8rem; line-height:1.55; }
 .term div { white-space:nowrap; }
 .lrow { display:flex; align-items:baseline; gap:.6rem; line-height:1.8; white-space:nowrap; }
 .llabel { width:9ch; flex:none; color:var(--gray); text-transform:lowercase; }
 .lmid { width:26ch; flex:none; }
 .lright { color:var(--gray); }
 .ltext { color:var(--white); }
 .toolbar { position:fixed; top:1rem; right:1.5rem; display:flex; flex-direction:column; gap:.5rem; align-items:flex-end; z-index:10; font-size:.8rem; }
 .tbrow { display:flex; gap:.5rem; align-items:center; }
 .tblabel { color:var(--terra); }
 .btn { background:#2b2629; color:var(--white); border:1px solid var(--track); border-radius:4px; padding:.3rem .8rem; cursor:pointer; font-family:inherit; font-size:.8rem; }
 .btn:hover { border-color:var(--coral); }
 .sel { background:#2b2629; color:var(--white); border:1px solid var(--track); border-radius:4px; padding:.3rem; font-family:inherit; font-size:.8rem; }
 .btn:disabled, .sel:disabled { opacity:.4; cursor:not-allowed; }
 .btn:disabled:hover { border-color:var(--track); }
 .dot { width:10px; height:10px; border-radius:50%; background:var(--track); display:inline-block; }
 .dot.on { background:var(--terra); box-shadow:0 0 8px var(--terra); }
 #srvstate { color:var(--gray); }
</style></head>
<body>
<div class="toolbar">
 <div class="tbrow">
  <span id="dot" class="dot"></span><span id="srvstate">checking...</span>
  <select id="preset" class="sel"><option value="b">b (default, prefill 2048)</option><option value="b1m">b (1M ctx)</option><option value="c">c (+BF16_TC, CPU heavy)</option><option value="solo">solo (RTX 4000 only)</option><option value="helper">helper (M10, legacy)</option></select>
  <button id="presetstart" class="btn" onclick="ctl('start')">Start</button>
  <button class="btn" onclick="ctl('stop')">Stop</button>
 </div>
 <div class="tbrow">
  <span id="ncdot" class="dot"></span><span id="ncstate">checking...</span>
  <span class="tblabel">Mistral 5 Nano</span>
  <select id="ncpreset" class="sel"><option value="nc-ep5">M10+K2200+RTX 128k</option><option value="nc-ep5-256k">M10+K2200+RTX 256k</option><option value="nc-ep4-128k">M10+RTX 128k</option><option value="nc-ep4-256k">M10+RTX 256k</option><option value="nc-ep4-512k">M10+RTX 512k</option><option value="nc-rtx">RTX 4000 only</option></select>
  <button id="ncpresetstart" class="btn" onclick="ncctl('start')">Start</button>
  <button class="btn" onclick="ncctl('stop')">Stop</button>
 </div>
</div>
<div class="card"><h2>Small Servers (M10 Dies)</h2>
<table><colgroup><col style="width:8rem"><col><col style="width:12rem"></colgroup>
<thead><tr><th>Instance</th><th>Controls</th><th class="num">State</th></tr></thead>
<tbody id="imagerows"></tbody></table></div>

<div class="card"><h2>GPUs</h2>
<table><colgroup><col style="width:3rem"><col style="width:10rem"><col><col><col style="width:5rem"><col style="width:8rem"></colgroup>
<thead><tr><th>#</th><th>Card</th><th>Util</th><th>VRAM</th><th class="num">Temp</th><th class="num">Power</th></tr></thead>
<tbody id="gpurows"></tbody></table></div>

<div class="card"><h2>Host</h2>
<table><colgroup><col style="width:7rem"><col><col style="width:12rem"></colgroup>
<thead><tr><th>Resource</th><th>Usage</th><th class="num">Detail</th></tr></thead>
<tbody id="hostrows"></tbody></table></div>

<div class="card" id="livecard-qwen" style="display:none"><h2>Live request - Qwen4</h2>
<div id="live" class="live">idle</div></div>
<div class="card" id="livecard-nc" style="display:none"><h2>Live request - Mistral 5 Nano</h2>
<div id="livenc" class="live">idle</div></div>

<script>
const SPIN = ["\u280b","\u2819","\u2839","\u2838","\u283c","\u2834","\u2826","\u2827","\u2807","\u280f"];
let spinTick = 0;
function bar(ratio, width, cls) {
  ratio = Math.max(0, Math.min(1, ratio || 0));
  const exact = ratio * width, filled = Math.floor(exact), frac = exact - filled;
  const solid = (filled >= width) ? width : (filled >= 2 && ratio < 0.999) ? filled - 1 : filled;
  let s = "\u2588".repeat(solid), used = solid;
  if (used < width && filled > solid) { s += "\u2593"; used++; }
  if (used < width && frac > 0.12) { s += frac > 0.62 ? "\u2593" : frac > 0.35 ? "\u2592" : "\u2591"; used++; }
  else if (used < width && filled > 0 && ratio < 0.999) { s += "\u2591"; used++; }
  const tail = "\u00b7".repeat(Math.max(0, width - used));
  return `<span class="bar ${cls||""}">${s}<span class="track">${tail}</span></span>`;
}
const fmt = n => n.toLocaleString("en-US");
function liveRow(label, ratio, mid, right) {
  return `<div class="lrow"><span class="llabel">${label}</span>${bar(ratio, 24)}<span class="lmid">${mid}</span><span class="lright">${right}</span></div>`;
}
function liveText(label, text) {
  return `<div class="lrow"><span class="llabel">${label}</span><span class="ltext">${text}</span></div>`;
}
function liveRows(L, nc) {
  let rows = [];
  if (L.prefill) {
    if (L.prefill.indeterminate) {
      rows.push(liveText('prefill', `${fmt(L.prefill.done)} tok · ${L.prefill.secs} s · avg ${L.prefill.tps.toFixed(0)} tok/s`));
    } else {
      const r = L.prefill.done / L.prefill.total;
      rows.push(liveRow('prefill', r,
        `${(100*r).toFixed(0).padStart(3)}%  ${fmt(L.prefill.done)}/${fmt(L.prefill.total)}`,
        `${L.prefill.tps.toFixed(0)} tok/s`));
    }
  }
  if (nc && L.phase) {
    const r = L.phase.max ? L.phase.done / L.phase.max : 0;
    rows.push(liveRow(L.phase.kind, r,
      `${(100*r).toFixed(0).padStart(3)}%  ${fmt(L.phase.done)}/${fmt(L.phase.max)}`,
      `${L.phase.tps.toFixed(1)} tok/s  ${L.phase.secs}s`));
  }
  if (L.last) {
    const d = L.last;
    rows.push(nc
      ? liveText('last', `gen ${fmt(d.gen_tokens)} tok  |  ${d.gen_tps.toFixed(1)} tok/s  |  expert cache ${d.cache}%`)
      : liveText('last', `gen ${fmt(d.gen_tokens)} tok  |  ${d.gen_tps.toFixed(1)} tok/s  |  prefill ${fmt(d.prompt_tokens)} tok @ ${d.prefill_tps.toFixed(0)} tok/s`));
  }
  const doneRows = (L.recent || []).slice().reverse().map((d2, i) => {
    const num = String((L.recent.length - i)).padStart(2, '0');
    return `<div>#${num}  ${fmt(d2.tokens).padStart(5)} tok  ${d2.secs.toFixed(1).padStart(6)}s  ${d2.tps.toFixed(1).padStart(4)} tok/s  cache ${String(d2.cache.toFixed(1)).padStart(4)}%  ${d2.reason}</div>`;
  }).join('');
  const term = doneRows ? `<div class="term">${doneRows}</div>` : '';
  return (rows.length ? rows.join('') : '<div class="k">idle</div>') + term;
}
function setLive(el, on) {
  // single switch for live areas: cards and small-server rows are shown only while their server runs
  if (el) el.style.display = on ? '' : 'none';
}
async function tick() {
  try {
    const j = await (await fetch('/stats')).json();
    if (j.error) throw new Error(j.error);
    document.getElementById('gpurows').innerHTML = j.gpus.map(g => {
      const util = parseInt(g['utilization.gpu']) || 0;
      const mu = parseInt(g['memory.used']) || 0, mt = parseInt(g['memory.total']) || 1;
      const temp = parseInt(g['temperature.gpu']);
      const tcls = isNaN(temp) ? '' : temp >= 85 ? 'err' : temp >= 70 ? 'live' : '';
      return `<tr><td>${g.index}</td><td>${g.name}</td>
        <td>${bar(util/100,14)}<span class="val">${util}%</span></td>
        <td>${bar(mu/mt,10,'terra')}<span class="val">${(mu/1024).toFixed(2)}/${(mt/1024).toFixed(1)} GiB</span></td>
        <td class="num ${tcls}"><span class="val">${isNaN(temp)?'n/a':temp+' \u00b0C'}</span></td>
        <td class="num"><span class="val">${g['power.draw']}/${g['power.limit']} W</span></td></tr>`;
    }).join('');
    document.getElementById('hostrows').innerHTML = `
      <tr><td>CPU</td><td>${bar(j.cpu.usage/100,14,'gray')}<span class="val">${j.cpu.usage.toFixed(1)}%</span></td><td class="num">load ${j.cpu.load1.toFixed(2)}</td></tr>
      <tr><td>RAM</td><td>${bar(j.ram.used_kb/j.ram.total_kb,14,'terra')}<span class="val">${(100*j.ram.used_kb/j.ram.total_kb).toFixed(1)}%</span></td><td class="num">${(j.ram.used_kb/1048576).toFixed(1)} / ${(j.ram.total_kb/1048576).toFixed(1)} GiB</td></tr>`;

    document.getElementById('live').innerHTML = liveRows(j.live || {}, false);
    document.getElementById('livenc').innerHTML = liveRows(j.live_nc || {}, true);
  } catch (e) {}
}
async function img() {
  try {
    const [st, mm] = await Promise.all([
      fetch('/image-status').then(r => r.json()),
      fetch('/media-models').then(r => r.json())
    ]);
    const opts = mm.models.map(m => `<option value="${m.id}">${m.id} (${m.type})</option>`).join('');
    document.getElementById('imagerows').innerHTML = st.instances.map(inst => `
      <tr><td>M10 die ${inst.die}</td>
      <td><select id="imgmodel${inst.die}" class="msel sel" onchange="imgmodel(${inst.die})">${opts}</select>
          <button class="mstart btn" onclick="imgctl('start', ${inst.die})">Start</button>
          <button class="btn" onclick="imgctl('stop', ${inst.die})">Stop</button></td>
      <td class="num"><span id="imgarea${inst.die}" class="live">\u25cf running :${8085 + inst.die}</span><span id="imgoff${inst.die}" class="k">\u25cb offline</span> <span class="k">${inst.model} \u00b7 ${inst.type}</span></td></tr>`).join('');
    for (const inst of st.instances) {
      const sel = document.getElementById('imgmodel' + inst.die);
      if (sel) sel.value = inst.model;
      setLive(document.getElementById('imgarea' + inst.die), inst.running);
      setLive(document.getElementById('imgoff' + inst.die), !inst.running);
    }
    mediaBusy = st.instances.some(inst => inst.running);
    applyGates();
  } catch (e) {}
}
async function imgmodel(die) {
  const sel = document.getElementById('imgmodel' + die);
  if (!sel) return;
  await fetch('/media-model?die=' + die + '&model=' + encodeURIComponent(sel.value), {method: 'POST'});
  setTimeout(img, 1000);
}
async function imgctl(what, die) {
  await fetch('/image-' + what + '?die=' + die, {method:'POST'});
  setTimeout(img, 3000);
}
img(); setInterval(img, 5000);
let qwenState = {server: false, helper: false}, ncState = {server: false, mode: ''}, mediaBusy = false;
function applyGates() {
  // the M10 dies cannot be shared: media servers are blocked while a server runs in an M10 mode,
  // and both server pickers are blocked while any media server runs.
  const m10busy = (qwenState.server && qwenState.helper) || (ncState.server && ncState.mode === '4 x M10');
  document.querySelectorAll('#imagerows .msel, #imagerows .mstart').forEach(el => el.disabled = m10busy);
  for (const id of ['preset', 'ncpreset', 'presetstart', 'ncpresetstart']) {
    const el = document.getElementById(id);
    if (el) el.disabled = mediaBusy;
  }
}
async function srv() {
  try {
    const j = await (await fetch('/server-status')).json();
    document.getElementById('srvstate').textContent = j.server ? (j.helper ? 'running \u00b7 helper' : 'running \u00b7 solo') : 'offline';
    document.getElementById('dot').className = j.server ? 'dot on' : 'dot';
    qwenState = j;
    setLive(document.getElementById('livecard-qwen'), !!j.server);
    setLive(document.getElementById('livecard-nc'), !!j.nc);
    applyGates();
  } catch (e) {}
}
async function ctl(what) {
  const q = what === 'start' ? '?preset=' + document.getElementById('preset').value : '';
  await fetch('/server-' + what + q, {method:'POST'});
  setTimeout(srv, 4000);
}
srv(); setInterval(srv, 5000);
async function ncsrv() {
  try {
    const j = await (await fetch('/nc-status')).json();
    document.getElementById('ncstate').textContent = j.server ? ('running \u00b7 ' + j.mode) : 'offline';
    document.getElementById('ncdot').className = j.server ? 'dot on' : 'dot';
    ncState = j;
    applyGates();
  } catch (e) {}
}
async function ncctl(what) {
  const q = what === 'start' ? '?preset=' + document.getElementById('ncpreset').value : '';
  await fetch('/nc-' + what + q, {method:'POST'});
  setTimeout(ncsrv, 4000);
}
ncsrv(); setInterval(ncsrv, 5000);
tick(); setInterval(tick, 1000);
</script></body></html>"""


def _cpu_times():
    with open("/proc/stat") as f:
        vals = [int(x) for x in f.readline().split()[1:]]
    idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
    return sum(vals), idle


def _cpu_usage():
    t1, i1 = _cpu_times()
    time.sleep(0.2)
    t2, i2 = _cpu_times()
    dt, di = t2 - t1, i2 - i1
    return 100.0 * (1.0 - di / dt) if dt > 0 else 0.0


def _ram():
    info = {}
    with open("/proc/meminfo") as f:
        for line in f:
            k, v = line.split(":", 1)
            info[k] = int(v.split()[0])
    total = info.get("MemTotal", 0)
    avail = info.get("MemAvailable", info.get("MemFree", 0))
    return {"total_kb": total, "used_kb": total - avail}


def _load1():
    try:
        with open("/proc/loadavg") as f:
            return float(f.read().split()[0])
    except (OSError, ValueError, IndexError):
        return 0.0


SERVER_CTL = "/usr/local/sbin/strata-ctl.sh"


def _running(pat):
    try:
        subprocess.check_output(["pgrep", "-f", pat], text=True, timeout=3)
        return True
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError):
        return False


def _helper_running():
    # The helper server is the strata binary started WITHOUT --serve;
    # the solo/helper engine itself runs with --serve.
    try:
        pids = subprocess.check_output(["pgrep", "-f", "build/b50/strata"], text=True, timeout=3).split()
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError):
        return False
    for pid in pids:
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                cmd = f.read().decode("utf-8", "replace")
        except OSError:
            continue
        if "--serve" not in cmd:
            return True
    return False


NC_UNITS = ("nc-ep5", "nc-ep5-256k", "nc-rtx", "nc-ep4-128k", "nc-ep4-256k", "nc-ep4-512k", "nc-m10", "nc-peer")
ALL_UNITS = ("b", "b1m", "c", "solo", "helper") + NC_UNITS
# What each preset occupies, so two servers are only kept apart when they really share cards.
UNIT_GPUS = {"b": {"rtx", "m10"}, "b1m": {"rtx", "m10"}, "c": {"rtx", "m10"}, "solo": {"rtx"}, "helper": {"rtx", "m10"},
             "nc-rtx": {"rtx"}, "nc-ep4-128k": {"rtx", "m10"},
             "nc-ep4-256k": {"rtx", "m10"}, "nc-ep4-512k": {"rtx", "m10"}, "nc-ep5": {"rtx", "m10"}, "nc-ep5-256k": {"rtx", "m10"}, "nc-m10": {"m10"}, "nc-peer": {"rtx", "m10"}}


def _active_units():
    out = []
    for u in ALL_UNITS:
        try:
            if subprocess.check_output(["systemctl", "is-active", f"strata-control@{u}.service"],
                                       text=True, timeout=3).strip() == "active":
                out.append(u)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError):
            pass
    return out


def _stop_conflicts(target):
    # one mode per group (Qwen / NemoChonk), and nothing that shares a card with the target
    grp = "qwen" if target in ("b", "b1m", "c", "solo", "helper") else "nc"
    for u in _active_units():
        if u == target:
            continue
        same = (("qwen" if u in ("b", "b1m", "c", "solo", "helper") else "nc") == grp)
        if same or (UNIT_GPUS[u] & UNIT_GPUS[target]):
            subprocess.run(["sudo", "-n", "systemctl", "stop", f"strata-control@{u}.service"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _nc_mode():
    for u in NC_UNITS:
        try:
            out = subprocess.check_output(["systemctl", "is-active", f"strata-control@{u}.service"],
                                          text=True, timeout=3).strip()
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError):
            continue
        if out == "active":
            return {"nc-m10": "4 x M10", "nc-peer": "RTX + M10 peer", "nc-rtx": "RTX only",
                    "nc-ep4-128k": "M10+RTX 128k", "nc-ep4-256k": "M10+RTX 256k", "nc-ep4-512k": "M10+RTX 512k", "nc-ep5": "M10+K2200+RTX 128k", "nc-ep5-256k": "M10+K2200+RTX 256k"}[u]
    return ""


def _nc_running():
    return _running("strata-nemochonk") or _nc_mode() != ""


def _serve_cfg():
    # The serve.server wrapper is shared by every server; its --config says which one.
    try:
        pids = subprocess.check_output(["pgrep", "-f", "serve.server"], text=True, timeout=3).split()
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError):
        return ""
    for pid in pids:
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                argv = f.read().decode("utf-8", "replace").split("\0")
        except OSError:
            continue
        for i, a in enumerate(argv):
            if a == "--config" and i + 1 < len(argv):
                return argv[i + 1]
    return ""


def _qwen_running():
    cfg = _serve_cfg()
    if cfg:
        return "serve-qwen4" in cfg
    return _running("serve.server") and _nc_mode() == ""


def _tail(path, nbytes=20000):
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - nbytes))
            return f.read().decode("utf-8", "replace")
    except OSError:
        return ""


RE_PREFILL = re.compile(r"reading the prompt:\s*([\d,]+)(?: of ([\d,]+))? tokens,\s*(\d+) s so far")
RE_DONE = re.compile(r"(?:^|\n)[^\n]*?(prefill|decode)\s+(\d+) tokens in ([\d.]+) ms\s*->\s*([\d.]+) tok/s")
RE_SERVE_DONE = re.compile(
    r"\[strata\] done:\s*([\d,]+) tokens in ([\d.]+) s \(([\d.]+) tok/s\) \(([^)]*)\), expert cache ([\d.]+)% hit")
RE_DRAFT = re.compile(r"\[strata\] drafting: (.+)")
RE_NC_PHASE = re.compile(r"\[strata\] (thinking|answering):\s*([\d,]+) of (?:budget )?([\d,]+)(?: \(max [\d,]+\))? tokens,\s*([\d.]+) tok/s,\s*(\d+) s")
RE_ENGINE_START = re.compile(r"engine started:|Loading Mistral|\[strata\].* engine started")


def _newest(pattern, exclude=""):
    files = [f for f in glob.glob(pattern) if not exclude or exclude not in f]
    return max(files, key=os.path.getmtime) if files else ""


def _live():
    live = {}
    txt = _tail(_newest(LOG_SERVE_GLOB, "-nc-") or LOG_SERVE)
    m = None
    for m in RE_PREFILL.finditer(txt):
        pass
    if m:
        done = int(m.group(1).replace(",", ""))
        total = int(m.group(2).replace(",", "")) if m.group(2) else done
        secs = max(1, int(m.group(3)))
        live["prefill"] = {"done": done, "total": total, "tps": done / secs}

    m2 = None
    recent = []
    for m2 in RE_SERVE_DONE.finditer(txt):
        recent.append({"tokens": int(m2.group(1).replace(",", "")), "secs": float(m2.group(2)),
                       "tps": float(m2.group(3)), "reason": m2.group(4), "cache": float(m2.group(5))})
    if recent:
        live["recent"] = recent[-20:]
    feat = None
    for fm in RE_DRAFT.finditer(txt):
        feat = fm.group(1).strip()
    if feat:
        live["features"] = feat

    etxt = _tail(LOG_ENGINE, 60000)
    prefill_tps = gen_tps = None
    prompt_n = gen_n = 0
    for m in RE_DONE.finditer(etxt):
        kind, n, ms, tps = m.group(1), int(m.group(2)), float(m.group(3)), float(m.group(4))
        if kind == "prefill":
            prefill_tps, prompt_n = tps, n
        else:
            gen_tps, gen_n = tps, n
    if prefill_tps and gen_tps:
        live["last"] = {"prompt_tokens": prompt_n, "prefill_tps": prefill_tps,
                        "gen_tokens": gen_n, "gen_tps": gen_tps}
    return live


def _current_run(txt):
    # only lines from the current server instance: everything before the last
    # engine-start marker is a leftover from a previous run
    start = 0
    for sm in RE_ENGINE_START.finditer(txt):
        start = sm.end()
    return txt[start:]


def _live_nc():
    # the NemoChonk wrapper (serve-server-nc-*.log): same done lines plus thinking/answering progress
    live = {}
    path = _newest(LOG_SERVE_NC_GLOB)
    if not path:
        return live
    txt = _tail(path, 60000)
    cur = _current_run(txt)
    m = None
    for m in RE_PREFILL.finditer(cur):
        pass
    last_done = None
    for last_done in RE_SERVE_DONE.finditer(cur):
        pass
    if m and (last_done is None or m.end() > last_done.start()):  # a finished request clears the stale bar
        done = int(m.group(1).replace(",", ""))
        secs = int(m.group(3))
        if m.group(2):
            total = int(m.group(2).replace(",", ""))
            live["prefill"] = {"done": done, "total": total, "tps": done / max(1, secs)}
        else:
            # no total: no percentage is possible, show an indeterminate row
            live["prefill"] = {"done": done, "secs": secs, "tps": done / max(1, secs),
                               "indeterminate": True}
    # a request that died without a done line must not leave a frozen bar behind:
    # progress lines are written every ~10 s, so a log untouched for 2 min is idle
    try:
        fresh = (time.time() - os.path.getmtime(path)) < 120
    except OSError:
        fresh = False
    if not fresh:
        live.pop("prefill", None)
    ph = None
    for ph in RE_NC_PHASE.finditer(cur):
        pass
    if ph and fresh:
        live["phase"] = {"kind": ph.group(1), "done": int(ph.group(2).replace(",", "")),
                         "max": int(ph.group(3).replace(",", "")), "tps": float(ph.group(4)),
                         "secs": int(ph.group(5))}
    recent = []
    for m2 in RE_SERVE_DONE.finditer(txt):
        recent.append({"tokens": int(m2.group(1).replace(",", "")), "secs": float(m2.group(2)),
                       "tps": float(m2.group(3)), "reason": m2.group(4), "cache": float(m2.group(5))})
    if recent:
        live["recent"] = recent[-20:]
        d = recent[-1]
        live["last"] = {"gen_tokens": d["tokens"], "gen_tps": d["tps"], "secs": d["secs"], "cache": d["cache"]}
    return live


def _read_json(path, default):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def _media_types():
    data = _read_json(MEDIA_TYPES_FILE, {})
    return data if isinstance(data, dict) else {}


def _media_selection():
    data = _read_json(MEDIA_SELECTION_FILE, {})
    return data if isinstance(data, dict) else {}


def _selected_model(die):
    model = _media_selection().get(str(die))
    return model if isinstance(model, str) and model else MEDIA_DEFAULT_MODEL


def _sd_active(die):
    try:
        st = subprocess.check_output(["systemctl", "is-active", f"sd-server@{die}.service"],
                                     text=True, timeout=3).strip()
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError):
        st = "inactive"
    return st == "active"


def _request_host(handler):
    host = (handler.headers.get("Host") or "").split(":")[0].strip()
    if not host or host in ("127.0.0.1", "localhost", "::1"):
        host = MEDIA_PUBLIC_HOST
    return host


def _media_status(host):
    types = _media_types()
    dies, instances = [], []
    for die in range(4):
        running = _sd_active(die)
        model = _selected_model(die)
        dies.append(running)
        instances.append({
            "die": die,
            "running": running,
            "model": model,
            "type": types.get(model, MEDIA_DEFAULT_TYPE),
            "baseURL": f"http://{host}:{MEDIA_PORT_BASE + die}/v1",
            "providerID": f"{model}-{die}",
        })
    return {"dies": dies, "instances": instances}


def _media_models():
    types = _media_types()
    selection = _media_selection()
    return {
        "models": [{"id": name, "type": kind} for name, kind in sorted(types.items())],
        "selected": {str(d): (selection.get(str(d)) or MEDIA_DEFAULT_MODEL) for d in range(4)},
    }


def _set_media_model(die, model):
    selection = _media_selection()
    selection[str(die)] = model
    tmp = MEDIA_SELECTION_FILE + ".tmp"
    with open(tmp, "w") as f:
        json.dump(selection, f, indent=2, sort_keys=True)
        f.write("\n")
    os.replace(tmp, MEDIA_SELECTION_FILE)


def get_stats():
    out = subprocess.check_output(
        ["nvidia-smi", f"--query-gpu={QUERY}", "--format=csv,noheader,nounits"],
        text=True, timeout=5)
    fields = QUERY.split(",")
    gpus = [dict(zip(fields, (v.strip() for v in line.split(","))))
            for line in out.strip().splitlines()]
    return {"gpus": gpus, "cpu": {"usage": _cpu_usage(), "load1": _load1()},
            "ram": _ram(), "live": _live(), "live_nc": _live_nc()}


class Handler(BaseHTTPRequestHandler):
    def _send(self, body, ctype="application/json", code=200):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/stats":
            try:
                body, ctype = json.dumps(get_stats()).encode(), "application/json"
            except Exception as e:  # noqa: BLE001
                body, ctype = json.dumps({"error": str(e)}).encode(), "application/json"
        elif path == "/server-status":
            self._send(json.dumps({"server": _qwen_running(),
                                   "helper": _helper_running(),
                                   "nc": _nc_mode()}).encode())
            return
        elif path == "/nc-status":
            self._send(json.dumps({"server": _nc_running(), "mode": _nc_mode()}).encode())
            return
        elif path in ("/image-status", "/media-status"):
            # /image-status is kept for backward compatibility; the payload is
            # generic media instance info ("dies" is the legacy boolean list).
            self._send(json.dumps(_media_status(_request_host(self))).encode())
            return
        elif path == "/media-models":
            self._send(json.dumps(_media_models()).encode())
            return
        elif path in ("/", "/index.html"):
            body, ctype = HTML.encode(), "text/html; charset=utf-8"
        else:
            self.send_response(404)
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if self.path.startswith("/media-model"):
            die = "0"
            model = ""
            if "die=" in self.path:
                die = self.path.split("die=")[1].split("&")[0]
            if "model=" in self.path:
                model = unquote(self.path.split("model=")[1].split("&")[0])
            if die not in ("0", "1", "2", "3") or not model:
                self._send(json.dumps({"ok": False, "error": "valid die and model required"}).encode(),
                           code=400)
                return
            _set_media_model(die, model)
            self._send(json.dumps({"ok": True, "die": int(die), "model": model}).encode())
            return
        if self.path.startswith("/image-start") or self.path.startswith("/image-stop"):
            action = "start" if self.path.startswith("/image-start") else "stop"
            die = "0"
            if "die=" in self.path:
                die = self.path.split("die=")[1].split("&")[0]
            if die not in ("0", "1", "2", "3"):
                die = "0"
            subprocess.run(["sudo", "-n", "systemctl", action, f"sd-server@{die}.service"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            self._send(b'{"ok":true}')
        elif self.path.startswith("/server-start"):
            preset = "b"
            if "preset=" in self.path:
                preset = self.path.split("preset=")[1].split("&")[0]
            if preset not in ("b", "b1m", "c", "solo", "helper"):
                preset = "b"
            _stop_conflicts(preset)
            subprocess.run(["sudo", "-n", "systemctl", "start", f"strata-control@{preset}.service"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            self._send(b'{"ok":true}')
        elif self.path == "/server-stop":
            # Stop everything, including engines started outside the strata-control@
            # units: strata-stop.service runs "strata-ctl.sh stop-all".
            subprocess.run(["sudo", "-n", "systemctl", "reset-failed", "strata-stop.service"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            subprocess.run(["sudo", "-n", "systemctl", "start", "strata-stop.service"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            self._send(b'{"ok":true}')
        elif self.path.startswith("/nc-start"):
            preset = "nc-m10"
            if "preset=" in self.path:
                preset = self.path.split("preset=")[1].split("&")[0]
            if preset not in NC_UNITS:
                preset = "nc-m10"
            _stop_conflicts(preset)
            subprocess.run(["sudo", "-n", "systemctl", "start", f"strata-control@{preset}.service"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            self._send(b'{"ok":true}')
        elif self.path == "/nc-stop":
            for p in NC_UNITS:
                subprocess.run(["sudo", "-n", "systemctl", "stop", f"strata-control@{p}.service"],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            self._send(b'{"ok":true}')
        else:
            self._send(b"not found", "text/plain", 404)

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()



