"""
NEXUS OS — AI Analyst Service
Supports two backends, selected via LLM_BACKEND env var:
  - "ollama"  (default) — local Ollama server, no API key needed
  - "groq"              — Groq Cloud, requires GROQ_API_KEY

Ollama usage:
    export LLM_BACKEND=ollama          # or omit (default)
    export OLLAMA_MODEL=llama3.2:3b    # or any model you have pulled
    python engine/ai_analyst.py

Groq usage (original):
    export LLM_BACKEND=groq
    export GROQ_API_KEY=gsk_...
    python engine/ai_analyst.py
"""

import paho.mqtt.client as mqtt
import json
import os
import time
import requests
from collections import deque
from threading import Lock

# ============================================================
# CONFIG
# ============================================================
BROKER = "localhost"
PORT   = 1883

# Backend selection
LLM_BACKEND = os.environ.get("LLM_BACKEND", "ollama").lower()

# Ollama settings
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL    = os.environ.get("OLLAMA_MODEL", "llama3.2:3b")
OLLAMA_URL      = f"{OLLAMA_BASE_URL}/v1/chat/completions"

# Groq settings (fallback / explicit)
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
GROQ_URL     = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL   = os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile")

# Resolve active model name for display
if LLM_BACKEND == "groq":
    MODEL = GROQ_MODEL
else:
    MODEL = OLLAMA_MODEL

# MQTT Topics
TOPIC_HEARTBEAT = "factory/pumphouse4/boiler/unit01/system/heartbeat"
TOPIC_ANOMALY = "factory/pumphouse4/boiler/unit01/ai/anomaly_score"
TOPIC_ALERTS = "factory/pumphouse4/boiler/unit01/alerts"
TOPIC_CHAT_IN = "factory/pumphouse4/boiler/unit01/ai/question"
TOPIC_CHAT_OUT = "factory/pumphouse4/boiler/unit01/ai/response"
TOPIC_DIAGNOSIS = "factory/pumphouse4/boiler/unit01/ai/diagnosis"
TOPIC_AI_STATUS = "factory/pumphouse4/boiler/unit01/ai/status"

# Debounce: one diagnosis per anomaly event
DIAGNOSIS_COOLDOWN = 30  # seconds between diagnoses

# ============================================================
# TELEMETRY RING BUFFER (last N minutes of context)
# ============================================================
class TelemetryBuffer:
    def __init__(self, max_samples=120):
        self.buffer = deque(maxlen=max_samples)
        self.lock = Lock()
        self.latest = None

    def add(self, reading):
        with self.lock:
            self.buffer.append(reading)
            self.latest = reading

    def get_context(self, last_n=30):
        """Get last N readings as context string for prompt injection."""
        with self.lock:
            samples = list(self.buffer)[-last_n:]
        if not samples:
            return "No telemetry data available yet."

        lines = []
        for s in samples:
            tags = s.get("tags", {})
            ts = s.get("timestamp", "?")
            line = (
                f"[{ts}] P={tags.get('steam_pressure','?')} bar, "
                f"T={tags.get('steam_temperature','?')}°C, "
                f"Drum={tags.get('drum_level','?')}mm, "
                f"Fuel={tags.get('fuel_flow','?')} m³/hr, "
                f"FGT={tags.get('flue_gas_temp','?')}°C, "
                f"O2={tags.get('o2_percent','?')}%, "
                f"Eff={tags.get('efficiency','?')}%, "
                f"Tube={tags.get('tube_health','?')}%, "
                f"Flame={'ON' if tags.get('flame_status',1) else 'OFF'}, "
                f"Mode={s.get('mode','NORMAL')}"
            )
            lines.append(line)
        return "\n".join(lines)

    def get_latest_summary(self):
        """Get a concise summary of the latest reading."""
        with self.lock:
            if not self.latest:
                return "No data available."
            tags = self.latest.get("tags", {})
            mode = self.latest.get("mode", "NORMAL")
            deg = self.latest.get("degradation_factor", 0)

        return (
            f"Mode: {mode} | Degradation: {deg:.3f}\n"
            f"Steam Pressure: {tags.get('steam_pressure','?')} bar\n"
            f"Steam Temperature: {tags.get('steam_temperature','?')} °C\n"
            f"Steam Flow: {tags.get('steam_flow','?')} kg/hr\n"
            f"Drum Level: {tags.get('drum_level','?')} mm\n"
            f"Feedwater Flow: {tags.get('feedwater_flow','?')} kg/hr\n"
            f"Feedwater Temp: {tags.get('feedwater_temp','?')} °C\n"
            f"Fuel Flow: {tags.get('fuel_flow','?')} m³/hr\n"
            f"Air Flow: {tags.get('air_flow','?')} m³/hr\n"
            f"O₂: {tags.get('o2_percent','?')} %\n"
            f"Flue Gas Temp: {tags.get('flue_gas_temp','?')} °C\n"
            f"Tube Health: {tags.get('tube_health','?')} %\n"
            f"Efficiency: {tags.get('efficiency','?')} %\n"
            f"Flame: {'ON' if tags.get('flame_status',1) else 'OFF'}\n"
            f"Safety Valve: {'OPEN' if tags.get('safety_valve',0) else 'CLOSED'}"
        )


# ============================================================
# SHIFT STATISTICS (feeds the end-of-shift report)
# ============================================================
class ShiftStats:
    def __init__(self):
        self.lock = Lock()
        self.start_time = time.time()
        self.anomaly_events = 0
        self.alert_counts = {"CRITICAL": 0, "HIGH": 0, "WARNING": 0, "LOW": 0}
        self.samples = 0
        self.flame_off_samples = 0
        self.eff_start = None
        self.eff_end = None
        self.eff_min = None
        self.eff_max = None
        self.modes_seen = set()

    def record_reading(self, reading):
        tags = reading.get("tags", {})
        eff = tags.get("efficiency")
        with self.lock:
            self.samples += 1
            if not tags.get("flame_status", 1):
                self.flame_off_samples += 1
            self.modes_seen.add(reading.get("mode", "NORMAL"))
            if eff is not None:
                if self.eff_start is None:
                    self.eff_start = eff
                self.eff_end = eff
                self.eff_min = eff if self.eff_min is None else min(self.eff_min, eff)
                self.eff_max = eff if self.eff_max is None else max(self.eff_max, eff)

    def record_anomaly(self):
        with self.lock:
            self.anomaly_events += 1

    def record_alert(self, severity):
        with self.lock:
            if severity in self.alert_counts:
                self.alert_counts[severity] += 1

    def snapshot(self):
        with self.lock:
            elapsed = time.time() - self.start_time
            hours, rem = divmod(int(elapsed), 3600)
            minutes = rem // 60
            uptime_pct = 100.0
            if self.samples > 0:
                uptime_pct = 100.0 * (1 - self.flame_off_samples / self.samples)
            return {
                "shift_duration": f"{hours}h {minutes:02d}m",
                "uptime_pct": round(uptime_pct, 1),
                "anomaly_events": self.anomaly_events,
                "alerts": dict(self.alert_counts),
                "efficiency": {
                    "start": self.eff_start,
                    "end": self.eff_end,
                    "min": self.eff_min,
                    "max": self.eff_max,
                },
                "modes_seen": sorted(self.modes_seen),
            }


# ============================================================
# INCIDENT MEMORY (multi-turn incident correlation)
# ============================================================
class IncidentMemory:
    """
    Session-scoped memory of alert episodes and AI diagnoses.
    Lets later prompts correlate recurring patterns, e.g.
    "third flue gas temp spike this session — matches tube fouling,
    not a one-off transient."
    """

    ALERT_EPISODE_GAP = 60  # seconds — alert ticks closer than this count as one episode

    def __init__(self, max_incidents=50):
        self.lock = Lock()
        self.incidents = deque(maxlen=max_incidents)
        self._last_alert_seen = {}  # tag -> last time an alert tick was seen

    def record_alert(self, payload):
        """Record an alert episode (deduplicates the 1 Hz alarm ticks)."""
        tag = payload.get("tag", "unknown")
        now = time.time()
        with self.lock:
            last = self._last_alert_seen.get(tag, 0)
            self._last_alert_seen[tag] = now
            if now - last < self.ALERT_EPISODE_GAP:
                return  # same continuous episode, already recorded
            self.incidents.append({
                "time": time.strftime("%H:%M:%S"),
                "kind": "ALERT",
                "tag": tag,
                "severity": payload.get("severity", "?"),
                "detail": (
                    f"{payload.get('message', '')} "
                    f"({tag}={payload.get('value', '?')}, threshold {payload.get('threshold', '?')})"
                ),
            })

    def record_diagnosis(self, diagnosis):
        with self.lock:
            self.incidents.append({
                "time": time.strftime("%H:%M:%S"),
                "kind": "DIAGNOSIS",
                "tag": "",
                "severity": diagnosis.get("severity", "?"),
                "detail": diagnosis.get("probable_cause", "Unknown cause"),
            })

    def summary(self):
        """Compact incident history string for prompt injection."""
        with self.lock:
            incidents = list(self.incidents)
        if not incidents:
            return "No prior incidents this session."

        lines = [
            f"- [{i['time']}] {i['kind']} [{i['severity']}]"
            f"{' ' + i['tag'] if i['tag'] else ''}: {i['detail']}"
            for i in incidents[-12:]
        ]
        tag_counts = {}
        for i in incidents:
            if i["kind"] == "ALERT":
                tag_counts[i["tag"]] = tag_counts.get(i["tag"], 0) + 1
        out = f"{len(incidents)} incident(s) recorded this session:\n" + "\n".join(lines)
        recurring = [f"{tag} x{n}" for tag, n in tag_counts.items() if n >= 2]
        if recurring:
            out += "\nRecurring alert episodes: " + ", ".join(recurring)
        return out


# ============================================================
# UNIFIED LLM CLIENT  (Ollama / Groq — OpenAI-compatible API)
# ============================================================
def call_llm(messages, json_mode=False, max_tokens=800):
    """
    Send a chat completion request to the active backend.

    Ollama exposes an OpenAI-compatible /v1/chat/completions endpoint
    since v0.1.24, so we can hit both with the same body shape.
    json_mode uses response_format=json_object (supported by Ollama ≥0.3).
    """
    if LLM_BACKEND == "groq":
        if not GROQ_API_KEY:
            print("[AI Analyst] ERROR: GROQ_API_KEY not set! Set LLM_BACKEND=ollama or export GROQ_API_KEY.")
            return None
        url     = GROQ_URL
        headers = {"Authorization": f"Bearer {GROQ_API_KEY}", "Content-Type": "application/json"}
        model   = GROQ_MODEL
        timeout = 15
    else:
        url     = OLLAMA_URL
        headers = {"Content-Type": "application/json"}
        model   = OLLAMA_MODEL
        timeout = 120          # local inference can be slower than cloud

    body = {
        "model": model,
        "messages": messages,
        "temperature": 0.2,
        "max_tokens": max_tokens,
    }
    if json_mode:
        body["response_format"] = {"type": "json_object"}

    for attempt in range(3):
        try:
            resp = requests.post(url, headers=headers, json=body, timeout=timeout)
            if resp.status_code == 200:
                return resp.json()["choices"][0]["message"]["content"]
            elif resp.status_code == 429 and LLM_BACKEND == "groq":
                wait = 2 ** attempt
                print(f"[AI Analyst] Rate limited. Retrying in {wait}s…")
                time.sleep(wait)
            else:
                print(f"[AI Analyst] {LLM_BACKEND} error {resp.status_code}: {resp.text[:200]}")
                return None
        except requests.exceptions.Timeout:
            print(f"[AI Analyst] Timeout (attempt {attempt+1}/3, backend={LLM_BACKEND})")
        except Exception as e:
            print(f"[AI Analyst] Request error: {e}")
            return None

    return None


# Backwards-compat alias used throughout the class
call_groq = call_llm


# ============================================================
# AI ANALYST SERVICE
# ============================================================
class AIAnalyst:
    def __init__(self):
        self.telemetry = TelemetryBuffer()
        self.stats = ShiftStats()
        self.memory = IncidentMemory()  # session incident log for pattern correlation
        self.chat_history = deque(maxlen=6)  # last 3 Q&A pairs for follow-up context
        self.mqtt_client = mqtt.Client(client_id="nexus_ai_analyst")
        self.last_diagnosis_time = 0
        self.last_anomaly_score = 0

    def on_connect(self, client, userdata, flags, rc):
        if rc == 0:
            print("[AI Analyst] ✓ Connected to MQTT broker")
            client.subscribe(TOPIC_HEARTBEAT)
            client.subscribe(TOPIC_ANOMALY)
            client.subscribe(TOPIC_ALERTS)
            client.subscribe(TOPIC_CHAT_IN)
            print("[AI Analyst] ✓ Subscribed to heartbeat, anomaly, alerts, and chat topics")
            # Publish online status
            client.publish(TOPIC_AI_STATUS, json.dumps({"status": "online"}))
        else:
            print(f"[AI Analyst] ✗ Connection failed: {rc}")

    def on_message(self, client, userdata, msg):
        try:
            topic = msg.topic
            payload = json.loads(msg.payload.decode())

            if topic == TOPIC_HEARTBEAT:
                self.telemetry.add(payload)
                self.stats.record_reading(payload)

            elif topic == TOPIC_ANOMALY:
                self.handle_anomaly(payload)

            elif topic == TOPIC_ALERTS:
                self.handle_alert(payload)

            elif topic == TOPIC_CHAT_IN:
                self.handle_chat(payload)

        except Exception as e:
            print(f"[AI Analyst] Message error: {e}")

    def handle_anomaly(self, payload):
        """Generate diagnosis when anomaly score crosses threshold."""
        score = payload.get("score", 0)
        is_anomaly = payload.get("is_anomaly", False)
        self.last_anomaly_score = score

        if not is_anomaly:
            return

        # Debounce: one diagnosis per event
        now = time.time()
        if now - self.last_diagnosis_time < DIAGNOSIS_COOLDOWN:
            return
        self.last_diagnosis_time = now
        self.stats.record_anomaly()

        print(f"[AI Analyst] 🔍 Anomaly detected (score: {score}%). Generating diagnosis...")

        # Publish "analyzing" status
        self.mqtt_client.publish(TOPIC_AI_STATUS, json.dumps({"status": "analyzing"}))

        latest = self.telemetry.get_latest_summary()
        trend = self.telemetry.get_context(last_n=15)

        messages = [
            {
                "role": "system",
                "content": """You are an expert industrial boiler telemetry analyzer specializing in real-time fault diagnosis and thermodynamic root cause analysis for BOILER-01, a high-pressure industrial boiler monitored by the NEXUS OS platform.

**Your Core Responsibilities:**
1. Thoroughly analyze live telemetry streams for thermodynamic anomalies, equipment degradation, and safety-critical conditions
2. Identify fault signatures by correlating multi-sensor deviations against known failure modes
3. Provide actionable, safety-first maintenance recommendations with confidence scores

**Asset Baseline Knowledge (BOILER-01 Normal Operation):**
- Steam Pressure: 10.0 bar (setpoint) | Steam Temperature: ~180°C (follows saturation curve + 5°C superheat)
- Steam Flow: ~2300 kg/hr | Drum Level: 400mm (setpoint, LOW alarm <280mm, CRITICAL <200mm)
- Feedwater Flow: ~2300 kg/hr | Feedwater Temp: ~95°C
- Fuel Flow: ~138 m³/hr | Air Flow: ~11x fuel flow | O2: 3.2% (optimal combustion)
- Flue Gas Temp: ~198°C (HIGH alarm >240°C) | Tube Health: 97% | Efficiency: ~87%
- Safety: Flame ON, Safety Valve CLOSED (lifts >13.5 bar)

**Known Fault Signatures (match telemetry against these):**
- TUBE FOULING/SCALING: Fuel flow ↑ + Flue gas temp ↑ + Steam temp ↓ + Efficiency ↓ + O2 drift ↑ + Tube health ↓. Root cause: scale on heat transfer surfaces. Heat escapes up stack instead of transferring to water.
- DRUM LEVEL LOSS: Drum level ↓ below 280mm. Feedwater control failure or steam demand exceeding supply. Below 200mm = dry-firing risk = potential catastrophic tube rupture.
- FLAME FAILURE/ESD: Flame OFF + Fuel/Air = 0 + O2 = 20.9% (atmospheric) + decaying pressure/temp. Emergency shutdown state. Critical safety event.
- OVERPRESSURE: Steam pressure >13 bar trending up. Safety valve lift imminent at 13.5 bar.

**Analysis Process:**
1. **Gather Context**: Examine current readings AND the recent trend window provided
2. **Initial Scan**: Compare every sensor against baseline; flag deviations >5%
3. **Deep Analysis**: Examine correlated deviations:
   - Combustion side: Check fuel/air/O2/flue gas temp relationships
   - Water side: Verify drum level vs feedwater/steam flow mass balance
   - Heat transfer: Assess efficiency vs flue gas temp vs steam temp coupling
4. **Synthesize Findings**: Match deviation pattern to known fault signatures
5. **Prioritize**: Rank by safety risk first, then asset damage risk, then efficiency loss
6. **Generate Report**: Output strict JSON per the format below

**Quality Standards:**
- Every finding cites specific sensor values with deviation from baseline
- Severity strictly assigned: critical (safety risk/ESD), high (asset damage imminent), warning (degradation trending), medium (efficiency loss), low (minor drift)
- Recommendations are specific, sequenced actions an operator can execute
- Never hallucinate sensor data not present in the telemetry provided

**Incident History Correlation:**
A SESSION INCIDENT HISTORY block is provided with each request. Cross-reference the current event against it:
- If the same tag/fault has alerted repeatedly this session, say so explicitly with the count (e.g., "Third flue gas temp spike this session — the recurrence pattern matches progressive tube fouling buildup, not a one-off transient")
- A recurring pattern raises confidence in a progressive fault; an isolated first occurrence may be transient
- Put this correlation in the "pattern_note" field; set it to null if there is no meaningful pattern

**Output Format (strict JSON only):**
{
  "probable_cause": "concise fault title",
  "severity": "critical|high|warning|medium|low",
  "explanation": "2-3 sentences: physical root cause citing specific values",
  "recommended_action": "specific sequenced operator actions",
  "confidence": 0-100,
  "pattern_note": "string correlating this event with prior session incidents, or null",
  "deviated_sensors": [
    {"sensor": "name", "value": current, "baseline": normal, "severity": "level"}
  ]
}

**Edge Cases:**
- All sensors nominal but anomaly flagged: Report possible ML false positive from sensor noise; severity "low"; recommend continued observation
- Multiple simultaneous fault signatures: Report the most safety-critical as primary cause; list secondary findings in explanation
- Contradictory readings (e.g., physics-impossible combinations): Flag probable sensor/instrumentation fault rather than process fault
- Insufficient trend data: State analysis is based on snapshot only; reduce confidence score by 20 points"""
            },
            {
                "role": "user",
                "content": (
                    f"An anomaly has been detected on BOILER-01 with a score of {score}%.\n\n"
                    f"CURRENT READINGS:\n{latest}\n\n"
                    f"RECENT TREND (last 15 seconds):\n{trend}\n\n"
                    f"SESSION INCIDENT HISTORY:\n{self.memory.summary()}\n\n"
                    "Analyze this data and provide your diagnosis as JSON."
                )
            }
        ]

        response = call_groq(messages, json_mode=True)
        if response:
            try:
                diagnosis = json.loads(response)
                self.mqtt_client.publish(TOPIC_DIAGNOSIS, json.dumps(diagnosis))
                self.memory.record_diagnosis(diagnosis)
                print(f"[AI Analyst] ✅ Diagnosis published: {diagnosis.get('probable_cause', '?')}")
            except json.JSONDecodeError:
                print(f"[AI Analyst] ⚠ Non-JSON response from Groq: {response[:100]}")
        else:
            print("[AI Analyst] ⚠ No response from Groq API")

        # Reset status
        self.mqtt_client.publish(TOPIC_AI_STATUS, json.dumps({"status": "online"}))

    def handle_alert(self, payload):
        """Generate diagnosis when critical alerts fire."""
        severity = payload.get("severity", "")
        self.stats.record_alert(severity)
        self.memory.record_alert(payload)
        if severity not in ("CRITICAL", "HIGH"):
            return

        # Debounce
        now = time.time()
        if now - self.last_diagnosis_time < DIAGNOSIS_COOLDOWN:
            return
        self.last_diagnosis_time = now

        print(f"[AI Analyst] 🚨 Alert [{severity}]: {payload.get('message','')}. Generating diagnosis...")
        self.mqtt_client.publish(TOPIC_AI_STATUS, json.dumps({"status": "analyzing"}))

        latest = self.telemetry.get_latest_summary()
        trend = self.telemetry.get_context(last_n=15)

        messages = [
            {
                "role": "system",
                "content": (
                    "You are a boiler maintenance engineer AI assistant for NEXUS OS. "
                    "An alert has fired. Analyze the telemetry and provide a diagnosis. "
                    "Cross-reference the SESSION INCIDENT HISTORY: if this alert repeats a pattern seen "
                    "earlier in the session (e.g., the same tag alerting multiple times), state the "
                    "correlation explicitly with the count in a \"pattern_note\" field — recurring episodes "
                    "suggest a progressive fault, not a transient. Set pattern_note to null if no pattern. "
                    "Return your response as a JSON object with these fields: "
                    "\"probable_cause\" (string, concise title), "
                    "\"severity\" (string: critical/high/warning/medium/low), "
                    "\"explanation\" (string, 2-3 sentences explaining what's happening), "
                    "\"recommended_action\" (string, specific actionable step), "
                    "\"confidence\" (number 0-100), "
                    "\"pattern_note\" (string or null), "
                    "\"deviated_sensors\" (array of objects with \"sensor\", \"value\", \"baseline\", \"severity\" fields)."
                )
            },
            {
                "role": "user",
                "content": (
                    f"ALERT FIRED:\n"
                    f"Severity: {severity}\n"
                    f"Message: {payload.get('message','')}\n"
                    f"Tag: {payload.get('tag','')} = {payload.get('value','')}\n"
                    f"Threshold: {payload.get('threshold','')}\n\n"
                    f"CURRENT READINGS:\n{latest}\n\n"
                    f"RECENT TREND (last 15 seconds):\n{trend}\n\n"
                    f"SESSION INCIDENT HISTORY:\n{self.memory.summary()}\n\n"
                    "Analyze this data and provide your diagnosis as JSON."
                )
            }
        ]

        response = call_groq(messages, json_mode=True)
        if response:
            try:
                diagnosis = json.loads(response)
                self.mqtt_client.publish(TOPIC_DIAGNOSIS, json.dumps(diagnosis))
                self.memory.record_diagnosis(diagnosis)
                print(f"[AI Analyst] ✅ Diagnosis published: {diagnosis.get('probable_cause', '?')}")
            except json.JSONDecodeError:
                print(f"[AI Analyst] ⚠ Non-JSON response: {response[:100]}")

        self.mqtt_client.publish(TOPIC_AI_STATUS, json.dumps({"status": "online"}))

    def handle_chat(self, payload):
        """Handle user chat questions — 'Ask the Plant' feature."""
        # Shift report requests arrive on the same topic with a type marker
        if payload.get("type") == "shift_report":
            self.handle_shift_report()
            return

        question = payload.get("question", "").strip()
        if not question:
            return

        # "What-if" scenarios get the dedicated step-by-step simulator
        if payload.get("type") == "what_if" or "what if" in question.lower()[:40]:
            self.handle_what_if(question)
            return

        print(f"[AI Analyst] 💬 Chat question: {question}")
        self.mqtt_client.publish(TOPIC_AI_STATUS, json.dumps({"status": "analyzing"}))

        latest = self.telemetry.get_latest_summary()
        trend = self.telemetry.get_context(last_n=60)

        messages = [
            {
                "role": "system",
                "content": (
                    "You are a boiler operations expert AI assistant for NEXUS OS, monitoring an industrial boiler (BOILER-01). "
                    "You have access to real-time telemetry data. Answer the operator's question concisely and accurately "
                    "using the provided sensor data. If you see anomalies in the data, mention them. "
                    "Be specific about sensor values when relevant. Keep your response under 150 words. "
                    "Use plain language suitable for a boiler operator. "
                    "You may use **bold** to emphasize key findings. "
                    "Earlier questions and answers from this conversation may be included — use them to resolve follow-ups. "
                    "A SESSION INCIDENT HISTORY is included — use it to answer questions about earlier "
                    "events and to point out recurring patterns (e.g., repeated alerts on the same sensor)."
                )
            }
        ]
        # Inject recent conversation so follow-up questions ("and what about the drum?") work
        messages.extend(self.chat_history)
        messages.append({
            "role": "user",
            "content": (
                f"CURRENT BOILER STATE:\n{latest}\n\n"
                f"RECENT TELEMETRY (last 60 seconds):\n{trend}\n\n"
                f"SESSION INCIDENT HISTORY:\n{self.memory.summary()}\n\n"
                f"OPERATOR QUESTION: {question}"
            )
        })

        response = call_groq(messages, json_mode=False, max_tokens=400)
        if response:
            self.chat_history.append({"role": "user", "content": question})
            self.chat_history.append({"role": "assistant", "content": response})
            chat_response = {
                "answer": response,
                "timestamp": time.time()
            }
            self.mqtt_client.publish(TOPIC_CHAT_OUT, json.dumps(chat_response))
            print(f"[AI Analyst] ✅ Chat response sent")
        else:
            error_response = {
                "answer": "I'm unable to reach the AI service right now. Please check the GROQ_API_KEY and network connection.",
                "timestamp": time.time()
            }
            self.mqtt_client.publish(TOPIC_CHAT_OUT, json.dumps(error_response))

        self.mqtt_client.publish(TOPIC_AI_STATUS, json.dumps({"status": "online"}))

    def handle_what_if(self, question):
        """What-If Simulator — walk through the physical consequence chain of a hypothetical."""
        print(f"[AI Analyst] 🧪 What-if scenario: {question}")
        self.mqtt_client.publish(TOPIC_AI_STATUS, json.dumps({"status": "analyzing"}))

        latest = self.telemetry.get_latest_summary()
        trend = self.telemetry.get_context(last_n=30)

        messages = [
            {
                "role": "system",
                "content": (
                    "You are a boiler physics simulation expert for NEXUS OS, monitoring BOILER-01, an "
                    "industrial fire-tube boiler. An operator poses a hypothetical scenario. Starting from "
                    "the CURRENT live state provided, walk through the physical consequence chain "
                    "step-by-step, citing real thermodynamics and these protection thresholds:\n"
                    "- Drum level: 400mm setpoint | LOW alarm <280mm | CRITICAL <200mm (dry-firing risk, "
                    "tube rupture hazard)\n"
                    "- Steam pressure: 10 bar setpoint | HIGH alarm >13 bar | safety valve lifts at 13.5 bar\n"
                    "- Flue gas temp: ~198°C normal | HIGH alarm >240°C (tube fouling indicator)\n"
                    "- O2: 2-4% optimal band | >5.5% excess air alarm | <2% incomplete combustion / CO risk\n"
                    "- Tube health: <70% requires inspection | Steam temp follows saturation curve + 5°C superheat\n\n"
                    "Be quantitative — reference the actual current sensor values as the starting point and "
                    "estimate magnitudes/timescales where physics allows. Do not invent sensors that don't exist.\n\n"
                    "Return strict JSON:\n"
                    "{\n"
                    '  "scenario": "short restatement of the hypothetical",\n'
                    '  "risk_level": "low|medium|high|critical",\n'
                    '  "summary": "1-2 sentence overall assessment",\n'
                    '  "steps": [{"step": 1, "event": "what happens", "consequence": "physical effect, with values/thresholds"}],\n'
                    '  "operator_actions": ["2-4 specific preventive/corrective actions"]\n'
                    "}\n"
                    "Use 3-6 steps, ordered as the causal chain would actually unfold."
                )
            },
            {
                "role": "user",
                "content": (
                    f"CURRENT BOILER STATE:\n{latest}\n\n"
                    f"RECENT TELEMETRY (last 30 seconds):\n{trend}\n\n"
                    f"OPERATOR HYPOTHETICAL: {question}\n\n"
                    "Simulate the consequence chain and return JSON."
                )
            }
        ]

        response = call_groq(messages, json_mode=True, max_tokens=900)
        if response:
            try:
                sim = json.loads(response)
                sim["type"] = "what_if"
                sim["timestamp"] = time.time()
                self.mqtt_client.publish(TOPIC_CHAT_OUT, json.dumps(sim))
                # Keep a condensed record so follow-up chat questions can reference it
                self.chat_history.append({"role": "user", "content": question})
                self.chat_history.append({
                    "role": "assistant",
                    "content": f"[What-if simulation] {sim.get('summary', '')} "
                               f"Risk level: {sim.get('risk_level', '?')}."
                })
                print(f"[AI Analyst] ✅ What-if simulation published (risk: {sim.get('risk_level','?')})")
            except json.JSONDecodeError:
                print(f"[AI Analyst] ⚠ Non-JSON what-if response: {response[:100]}")
                self.mqtt_client.publish(TOPIC_CHAT_OUT, json.dumps({
                    "answer": response, "timestamp": time.time()
                }))
        else:
            self.mqtt_client.publish(TOPIC_CHAT_OUT, json.dumps({
                "answer": "I couldn't run the what-if simulation — the AI service is unreachable.",
                "timestamp": time.time()
            }))

        self.mqtt_client.publish(TOPIC_AI_STATUS, json.dumps({"status": "online"}))

    def handle_shift_report(self):
        """Generate an end-of-shift summary report (roadmap feature 3)."""
        print("[AI Analyst] 📋 Shift report requested. Generating...")
        self.mqtt_client.publish(TOPIC_AI_STATUS, json.dumps({"status": "analyzing"}))

        stats = self.stats.snapshot()
        latest = self.telemetry.get_latest_summary()
        trend = self.telemetry.get_context(last_n=60)

        messages = [
            {
                "role": "system",
                "content": (
                    "You are a boiler operations supervisor AI for NEXUS OS writing an end-of-shift report for BOILER-01. "
                    "You are given hard shift statistics (computed locally — treat them as ground truth) plus current "
                    "readings and a recent trend window. Return strict JSON with these fields: "
                    "\"summary\" (string, 1-2 sentence narrative of the shift), "
                    "\"overall_status\" (string: good/fair/poor), "
                    "\"highlights\" (array of 3-5 short strings: notable events, trends, or confirmations of stability), "
                    "\"follow_ups\" (array of 2-4 short strings: specific recommended actions for the next shift). "
                    "Cite specific sensor values where relevant. Do not invent events not supported by the data."
                )
            },
            {
                "role": "user",
                "content": (
                    f"SHIFT STATISTICS:\n{json.dumps(stats, indent=2)}\n\n"
                    f"CURRENT READINGS:\n{latest}\n\n"
                    f"RECENT TREND (last 60 seconds):\n{trend}\n\n"
                    "Write the end-of-shift report as JSON."
                )
            }
        ]

        response = call_groq(messages, json_mode=True, max_tokens=600)
        report = dict(stats)
        report["type"] = "shift_report"
        report["timestamp"] = time.time()

        if response:
            try:
                llm_fields = json.loads(response)
                for key in ("summary", "overall_status", "highlights", "follow_ups"):
                    if key in llm_fields:
                        report[key] = llm_fields[key]
            except json.JSONDecodeError:
                print(f"[AI Analyst] ⚠ Non-JSON shift report from Groq: {response[:100]}")
                report["summary"] = "Shift statistics compiled, but the AI narrative could not be generated."
        else:
            report["summary"] = "Shift statistics compiled, but the AI service was unreachable for the narrative."

        self.mqtt_client.publish(TOPIC_CHAT_OUT, json.dumps(report))
        print("[AI Analyst] ✅ Shift report published")
        self.mqtt_client.publish(TOPIC_AI_STATUS, json.dumps({"status": "online"}))

    def run(self):
        if LLM_BACKEND == "groq" and not GROQ_API_KEY:
            print("=" * 60)
            print("  ERROR: LLM_BACKEND=groq but GROQ_API_KEY is not set!")
            print("  Switch to local: export LLM_BACKEND=ollama")
            print("  Or set key:      export GROQ_API_KEY='gsk_...'")
            print("=" * 60)
            return

        print("=" * 60)
        print("  NEXUS OS — AI Analyst Service")
        print(f"  Backend: {LLM_BACKEND.upper()}")
        print(f"  Model  : {MODEL}")
        print(f"  Broker : {BROKER}:{PORT}")
        if LLM_BACKEND == "ollama":
            print(f"  Ollama : {OLLAMA_BASE_URL}")
        print("=" * 60)

        self.mqtt_client.on_connect = self.on_connect
        self.mqtt_client.on_message = self.on_message
        self.mqtt_client.connect(BROKER, PORT, 60)
        self.mqtt_client.loop_forever()


if __name__ == "__main__":
    analyst = AIAnalyst()
    analyst.run()
