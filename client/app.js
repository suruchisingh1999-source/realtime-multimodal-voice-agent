// Browser client: captures mic + camera, streams them over one WebSocket,
// plays the reply audio, and shows live latency numbers.
const $ = (id) => document.getElementById(id);
const FRAME_INTERVAL_MS = 500;   // 2 fps; the server decides which frames matter
const FRAME_MAX_SIDE = 512;

let ws, stream, recCtx, playCtx, player, frameTimer;
let running = false, retryMs = 250, reconnects = 0;
let cancelledUpTo = 0, lastCancelTurn = 0;
const speechEndAt = {};          // turn -> performance.now() when the server said speech_end
const lastWordAt = {};           // turn -> performance.now() of the VAD's speech end in the mic stream
const audioTurns = new Set();
const ttfabs = [], lastWords = [];
// When each 20 ms mic chunk was sent, so a sample position from the server can be put
// back on this page's clock (ring buffer: the last ~80 s).
const RING = 4096, chunkSentAt = new Float64Array(RING);
let chunksSent = 0;
const bubbles = {};

$("go").onclick = () => (running ? stop() : start());

async function start() {
  $("err").textContent = "";
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true },
      video: { width: 640, height: 480 },
    });
  } catch (e) { $("err").textContent = "Camera/mic permission denied: " + e.message; return; }
  $("cam").srcObject = stream;

  playCtx = new AudioContext({ sampleRate: 24000 });
  await playCtx.audioWorklet.addModule("/static/player-worklet.js");
  player = new AudioWorkletNode(playCtx, "player");
  player.connect(playCtx.destination);
  player.port.onmessage = onPlayer;

  recCtx = new AudioContext({ sampleRate: 16000 });
  await recCtx.audioWorklet.addModule("/static/recorder-worklet.js");
  const src = recCtx.createMediaStreamSource(stream);
  const rec = new AudioWorkletNode(recCtx, "recorder");
  rec.port.onmessage = (e) => {
    if (ws && ws.readyState === 1) { ws.send(e.data); chunkSentAt[chunksSent++ % RING] = performance.now(); }
    const a = new Int16Array(e.data); let m = 0;
    for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i]));
    $("vad").style.width = Math.min(100, (m / 12000) * 100) + "%";
  };
  src.connect(rec);

  running = true;
  connect();
  frameTimer = setInterval(sendFrame, FRAME_INTERVAL_MS);
  $("go").textContent = "Stop"; $("go").className = "stop";
}

// The socket can drop (Wi-Fi blip, server restart). Mic and camera keep running;
// only the socket is reopened, with exponential backoff capped at 4 s.
function connect() {
  const sock = new WebSocket(location.origin.replace(/^http/, "ws") + "/ws");
  sock.binaryType = "arraybuffer";
  sock.onmessage = onMessage;
  sock.onopen = () => {
    if (reconnects) log("system", `reconnected (attempt ${reconnects})`);
    retryMs = 250;
    cancelledUpTo = 0; audioTurns.clear();            // turn ids restart per server session
    chunksSent = 0;                                   // and so does the server's sample count
  };
  sock.onclose = () => {
    if (!running || ws !== sock) return;
    player.port.postMessage({ type: "flush" });       // never keep talking over a dead session
    setState("RECONNECTING"); reconnects++;
    log("system", `connection lost, retrying in ${retryMs} ms`);
    setTimeout(() => { if (running) connect(); }, retryMs);
    retryMs = Math.min(retryMs * 2, 4000);
  };
  ws = sock;
}

function stop() {
  running = false;
  clearInterval(frameTimer);
  const w = ws; ws = null; if (w) w.close();
  if (stream) stream.getTracks().forEach((t) => t.stop());
  if (recCtx) recCtx.close(); if (playCtx) playCtx.close();
  $("go").textContent = "Start"; $("go").className = ""; setState("IDLE");
}

const canvas = document.createElement("canvas");
function sendFrame() {
  const v = $("cam"); if (!v.videoWidth || !ws || ws.readyState !== 1) return;
  const s = Math.min(1, FRAME_MAX_SIDE / Math.max(v.videoWidth, v.videoHeight));
  canvas.width = Math.round(v.videoWidth * s); canvas.height = Math.round(v.videoHeight * s);
  canvas.getContext("2d").drawImage(v, 0, 0, canvas.width, canvas.height);
  const data = canvas.toDataURL("image/jpeg", 0.7).split(",")[1];
  ws.send(JSON.stringify({ type: "frame", data }));
}

function send(obj) { if (ws && ws.readyState === 1) ws.send(JSON.stringify(obj)); }

function onMessage(e) {
  if (e.data instanceof ArrayBuffer) {
    const turn = new DataView(e.data).getUint32(0, true);
    if (turn <= cancelledUpTo) return;                 // late audio from a cancelled turn
    const pcm = new Int16Array(e.data, 4);
    const f = new Float32Array(pcm.length);
    for (let i = 0; i < pcm.length; i++) f[i] = pcm[i] / 32768;
    audioTurns.add(turn);
    player.port.postMessage({ type: "push", samples: f, turn }, [f.buffer]);
    return;
  }
  const m = JSON.parse(e.data);
  switch (m.type) {
    case "hello": $("backend").textContent = Object.entries(m.config.backends).map(([k, v]) => `${k}:${v}`).join(" "); break;
    case "error": $("err").textContent = m.message; break;
    case "state": setState(m.state); break;
    case "event":
      if (m.name === "speech_end") {
        speechEndAt[m.turn] = performance.now();
        // audio_pos_ms: where the VAD put the end of speech (start of the trailing silence), in
        // ms of audio since the session began. The chunk holding that sample was sent at
        // chunkSentAt[i]; step back to the sample itself (16 samples per ms).
        const pos = Math.round((m.audio_pos_ms ?? -1) * 16), i = Math.floor(pos / 320);
        if (pos >= 0 && i < chunksSent && chunksSent - i < RING)
          lastWordAt[m.turn] = chunkSentAt[i % RING] - (320 - (pos % 320)) / 16;
      }
      if (m.name === "transcript_final") bubble(m.turn, "you", m.text, true);
      break;
    case "transcript": bubble(m.turn, "you", m.text, false); break;
    case "assistant_text": appendAssistant(m.turn, m.text); break;
    case "cancel":
      player.port.postMessage({ type: "flush" });       // stop sound first, then bookkeeping
      cancelledUpTo = Math.max(cancelledUpTo, m.turn); lastCancelTurn = m.turn;
      const b = bubbles["a" + m.turn]; if (b) b.classList.add("cut");
      break;
    case "audio_end":
      if (audioTurns.has(m.turn)) player.port.postMessage({ type: "end" });
      else send({ type: "playback_ended", turn: m.turn });
      break;
    case "vision": $("frames").textContent = `${m.frames_received} / ${m.frames_kept}`; break;
    case "metrics": showMetrics(m.record); break;
  }
}

function onPlayer(e) {
  const m = e.data;
  if (m.type === "started" && m.turn > cancelledUpTo) {
    const now = performance.now(), t0 = speechEndAt[m.turn], tw = lastWordAt[m.turn];
    // The player reports when it starts outputting; the sound reaches the speaker after the
    // device's output latency, so that is added.
    const out = 1000 * ((playCtx.outputLatency || 0) + (playCtx.baseLatency || 0));
    const lw = tw ? Math.round(now + out - tw) : null;
    send({ type: "playback_started", turn: m.turn, client_ms: t0 ? Math.round(now - t0) : null, last_word_ms: lw });
    if (lw != null) {
      lastWords.push(lw);
      const el = $("lastword"); el.textContent = lw; el.className = "big " + (lw < 500 ? "ok" : "slow");
      $("lwpct").textContent = `${Math.round(pct(lastWords, 0.5))} / ${Math.round(pct(lastWords, 0.95))} ms`;
    }
    if (t0) $("ttfab2").textContent = `played on speakers: ${Math.round(now + out - t0)} ms after end of turn`;
  } else if (m.type === "ended") send({ type: "playback_ended", turn: m.turn });
  else if (m.type === "flushed") send({ type: "playback_flushed", turn: lastCancelTurn });
}

function setState(s) { $("state").textContent = s; $("state").className = "badge " + s; }

function bubble(turn, who, text, final) {
  const key = (who === "you" ? "u" : "a") + turn;
  let el = bubbles[key];
  if (!el) { el = document.createElement("div"); el.className = "msg"; bubbles[key] = el; $("log").appendChild(el); }
  el.innerHTML = `<span class="who">${who}</span>`; el.append(text + (final ? "" : " …"));
  $("log").scrollTop = 1e9;
}
function appendAssistant(turn, text) {
  const el = bubbles["a" + turn];
  if (el) { el.append(" " + text); $("log").scrollTop = 1e9; } else bubble(turn, "agent", text, true);
}
let sysN = 0;
function log(who, text) { bubble("sys" + sysN++, who, text, true); }

const pct = (a, p) => { const s = [...a].sort((x, y) => x - y); return s[Math.min(s.length - 1, Math.floor(p * s.length))]; };
function showMetrics(r) {
  const st = r.stages_ms || {};
  if (r.vision) {
    $("imgs").textContent = `${r.vision.images_sent} (${Math.round(r.vision.image_bytes / 1024)} KB)`;
    $("frames").textContent = `${r.vision.frames_received} / ${r.vision.frames_kept}`;  // the "vision" message only comes on a kept frame
  }
  if (r.barge_in) $("barge").textContent = `${r.barge_in.server_cancel_ms ?? "–"} / ${r.barge_in.flush_ack_ms ?? "–"} ms`;
  if (st.ttfab_server == null) return;
  ttfabs.push(st.ttfab_server);
  $("ttfab").textContent = Math.round(st.ttfab_server);
  const rows = [["ASR final", st.asr_final], ["Frames ready", st.frames_selected], ["LLM first token", st.llm_first_token],
    ["First sentence", st.first_sentence], ["TTS first byte", st.tts_first_byte], ["First audio sent", st.ttfab_server]];
  $("stages").innerHTML = "<tr><th>Stage</th><th>ms after end of turn</th></tr>" +
    rows.map(([k, v]) => `<tr><td>${k}</td><td>${v == null ? "–" : Math.round(v)}</td></tr>`).join("");
  $("n").textContent = ttfabs.length;
  $("pct").textContent = `${Math.round(pct(ttfabs, 0.5))} / ${Math.round(pct(ttfabs, 0.95))} ms`;
}
