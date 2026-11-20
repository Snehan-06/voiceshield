"""
main.py - FastAPI server. Three ways audio can arrive, one shared detector:

  1. WS  /ws/stream     browser mic / captured tab audio  (16 kHz)
  2. POST /twilio/voice + WS /ws/twilio
                        REAL PHONE CALLS routed through a Twilio number (8 kHz mu-law)
  3. WS  /ws/dashboard  the web page listens here; it lights up by itself when a call starts

Run:  uvicorn main:app --port 8000
Env:  FORWARD_TO=+91XXXXXXXXXX   (your real phone; Twilio rings it for incoming calls)
      WATCH_TRACK=inbound_track  (the caller's voice. Use outbound_track for calls you place)
"""
import base64, json, os, re, sqlite3, time
from urllib.parse import parse_qs
import numpy as np
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles
from detector import score, level, SR

app = FastAPI(title="VoiceShield AI")
FORWARD_TO = os.getenv("FORWARD_TO", "")
WATCH_TRACK = os.getenv("WATCH_TRACK", "inbound_track")

# ---- privacy: only numbers (risk + features) are saved, never audio ----
db = sqlite3.connect("voiceshield.db", check_same_thread=False)
db.execute("CREATE TABLE IF NOT EXISTS logs(ts REAL, risk REAL, level TEXT, features TEXT)")

ADVICE = {
    "safe":   "Voice sounds natural. Stay alert to unusual requests.",
    "warn":   "Possible synthetic voice. Do not share OTPs or money details.",
    "verify": "Verify now: hang up and call back on a number you already saved.",
    "block":  "Likely cloned voice. Stop the call and report it.",
}


class Session:
    """One live call/stream: collects audio, scores a 2 s window every 1 s, smooths the risk."""
    def __init__(self, narrowband=False):
        self.buf, self.smooth, self.narrow = np.zeros(0, np.int16), None, narrowband

    def feed(self, pcm16):
        out = []
        self.buf = np.concatenate([self.buf, pcm16])
        while len(self.buf) >= 2 * SR:
            window, self.buf = self.buf[: 2 * SR], self.buf[SR:]
            risk, feats = score(window, self.narrow)
            if risk is None:
                out.append({"silent": True}); continue
            self.smooth = risk if self.smooth is None else 0.6 * self.smooth + 0.4 * risk
            lv = level(self.smooth)
            r = {"risk": round(self.smooth, 1), "level": lv, "advice": ADVICE[lv], "features": feats}
            db.execute("INSERT INTO logs VALUES(?,?,?,?)", (time.time(), r["risk"], lv, json.dumps(feats)))
            db.commit()
            out.append(r)
        return out


# ---------- 1. browser microphone / tab audio ----------
@app.websocket("/ws/stream")
async def stream(ws: WebSocket):
    await ws.accept()
    s = Session()
    try:
        while True:
            pcm = np.frombuffer(await ws.receive_bytes(), dtype=np.int16)
            for r in s.feed(pcm):
                await ws.send_json(r)
    except WebSocketDisconnect:
        pass


# ---------- 3. dashboards (the web page) ----------
dashboards = set()

async def publish(msg):
    for d in list(dashboards):
        try:
            await d.send_json(msg)
        except Exception:
            dashboards.discard(d)

@app.websocket("/ws/dashboard")
async def dashboard(ws: WebSocket):
    await ws.accept(); dashboards.add(ws)
    try:
        while True:
            await ws.receive_text()                 # keeps the connection open
    except WebSocketDisconnect:
        pass
    finally:
        dashboards.discard(ws)


# ---------- 2. real phone calls via Twilio ----------
def ulaw_to_pcm16(b: bytes) -> np.ndarray:
    """Phone audio is 8-bit mu-law. This converts it to normal 16-bit samples."""
    u = np.invert(np.frombuffer(b, np.uint8))
    mag = (((u & 0x0F).astype(np.int32) << 3) + 0x84) << ((u >> 4) & 7)
    mag -= 0x84
    return np.where(u & 0x80, -mag, mag).astype(np.int16)

@app.post("/twilio/voice")
async def twilio_voice(request: Request):
    """Twilio calls this when someone dials your Twilio number. We reply with TwiML:
    'send a copy of the audio to /ws/twilio, then connect the call to the real phone'."""
    form = parse_qs((await request.body()).decode())
    caller = re.sub(r"[^+0-9]", "", form.get("From", ["unknown"])[0]) or "unknown"
    host = request.headers.get("host")
    xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<Response>
  <Start><Stream url="wss://{host}/ws/twilio" track="both_tracks">
    <Parameter name="from" value="{caller}"/></Stream></Start>
  <Dial>{FORWARD_TO}</Dial>
</Response>"""
    return Response(xml, media_type="text/xml")

@app.websocket("/ws/twilio")
async def twilio_stream(ws: WebSocket):
    await ws.accept()
    s, caller = Session(narrowband=True), "unknown"
    try:
        while True:
            m = json.loads(await ws.receive_text())
            if m["event"] == "start":
                caller = m["start"].get("customParameters", {}).get("from", "unknown")
                await publish({"type": "call_start", "caller": caller})
            elif m["event"] == "media" and m["media"]["track"] == WATCH_TRACK:
                p8 = ulaw_to_pcm16(base64.b64decode(m["media"]["payload"]))
                p16 = np.interp(np.arange(0, len(p8), 0.5), np.arange(len(p8)), p8).astype(np.int16)  # 8k -> 16k
                for r in s.feed(p16):
                    await publish({"type": "result", "caller": caller, **r})
            elif m["event"] == "stop":
                break
    except WebSocketDisconnect:
        pass
    finally:
        await publish({"type": "call_end"})


@app.get("/api/history")
def history(limit: int = 50):
    rows = db.execute("SELECT ts,risk,level FROM logs ORDER BY ts DESC LIMIT ?", (limit,))
    return [{"ts": r[0], "risk": r[1], "level": r[2]} for r in rows]


app.mount("/", StaticFiles(directory=os.path.join(os.path.dirname(__file__), "..", "frontend"), html=True), name="frontend")
