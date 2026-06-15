"""
NEXUS OS — Boiler Synthetic Data Engine
Physics-based MQTT publisher
Simulates a real industrial boiler with:
- Thermodynamic relationships
- Realistic sensor noise
- Three operating modes
- Fault injection capability
"""

import paho.mqtt.client as mqtt
import numpy as np
import json
import time
import math
import threading
from datetime import datetime

# ============================================================
# MQTT CONFIG
# ============================================================
BROKER_HOST = "localhost"
BROKER_PORT = 1883
PUBLISH_INTERVAL = 1.0  # seconds

# ============================================================
# TOPIC MAP — Unified Namespace Pattern
# ============================================================
BASE = "factory/pumphouse4/boiler"
TOPICS = {
    # Steam Side
    "steam_pressure":     f"{BASE}/unit01/steam/pressure",
    "steam_temperature":  f"{BASE}/unit01/steam/temperature",
    "steam_flow":         f"{BASE}/unit01/steam/flow",

    # Water Side
    "drum_level":         f"{BASE}/unit01/water/drum_level",
    "feedwater_flow":     f"{BASE}/unit01/water/feedwater_flow",
    "feedwater_temp":     f"{BASE}/unit01/water/feedwater_temp",

    # Combustion Side
    "fuel_flow":          f"{BASE}/unit01/combustion/fuel_flow",
    "air_flow":           f"{BASE}/unit01/combustion/air_flow",
    "o2_percent":         f"{BASE}/unit01/combustion/o2_percent",
    "flue_gas_temp":      f"{BASE}/unit01/combustion/flue_gas_temp",

    # Safety
    "flame_status":       f"{BASE}/unit01/safety/flame_status",
    "safety_valve":       f"{BASE}/unit01/safety/safety_valve",
    "tube_health":        f"{BASE}/unit01/safety/tube_health",

    # Derived / KPIs
    "efficiency":         f"{BASE}/unit01/kpi/efficiency",
    "heat_rate":          f"{BASE}/unit01/kpi/heat_rate",

    # System
    "heartbeat":          f"{BASE}/unit01/system/heartbeat",
    "mode":               f"{BASE}/unit01/system/mode",
    "alerts":             f"{BASE}/unit01/alerts",
}

# ============================================================
# BOILER STATE MACHINE
# ============================================================
class BoilerState:
    def __init__(self):
        self.reset()

    def reset(self):
        # Operating mode
        # 0 = Normal, 1 = Degrading, 2 = Critical, 3 = Fault
        self.mode = 0
        self.tick = 0
        self.fault_injected = False
        self.degradation_factor = 0.0  # 0.0 to 1.0

        # Base setpoints (what controller is trying to achieve)
        self.steam_pressure_setpoint = 10.0     # bar
        self.drum_level_setpoint = 400.0        # mm
        self.steam_temp_setpoint = 180.0        # °C

        # Actual values (start at normal)
        self.steam_pressure = 10.0
        self.steam_temperature = 180.0
        self.steam_flow = 2300.0
        self.drum_level = 400.0
        self.feedwater_flow = 2300.0
        self.feedwater_temp = 95.0
        self.fuel_flow = 138.0
        self.air_flow = 1520.0
        self.o2_percent = 3.2
        self.flue_gas_temp = 198.0
        self.flame_status = 1
        self.safety_valve = 0
        self.tube_health = 97.0
        self.efficiency = 87.0
        self.heat_rate = 10500.0

        # Lag buffers (real sensors have lag)
        self.pressure_buffer = [10.0] * 5
        self.temp_buffer = [180.0] * 8
        self.fluegas_buffer = [198.0] * 12

# ============================================================
# PHYSICS ENGINE
# ============================================================
class BoilerPhysicsEngine:
    """
    Simulates thermodynamic relationships between boiler variables.
    Based on simplified steam table approximations.
    """

    def __init__(self):
        self.state = BoilerState()

    def gaussian_noise(self, value, sigma_pct=0.008):
        """Add realistic Gaussian sensor noise"""
        sigma = abs(value) * sigma_pct
        return value + np.random.normal(0, sigma)

    def lag_filter(self, buffer, new_value, lag_strength=0.85):
        """
        Simulates sensor/process lag using exponential smoothing.
        Real boiler sensors don't respond instantly.
        """
        smoothed = lag_strength * buffer[-1] + (1 - lag_strength) * new_value
        buffer.append(smoothed)
        buffer.pop(0)
        return smoothed

    def steam_table_approx(self, pressure_bar):
        """
        Approximates saturation temperature from pressure.
        Based on simplified Antoine equation for water.
        Real relationship — not made up.
        """
        # T_sat (°C) = 42.677 * P^0.2876 (empirical approximation)
        t_sat = 42.677 * (pressure_bar ** 0.2876) * 10
        return min(max(t_sat, 100), 250)

    def calculate_efficiency(self, flue_gas_temp, o2_percent, degradation):
        """
        Boiler efficiency drops as:
        - Flue gas temp rises (heat loss up stack)
        - O2 increases (excess air = heat loss)
        - Tube scaling increases (heat transfer drops)
        """
        stack_loss = (flue_gas_temp - 150) * 0.04
        excess_air_loss = max(0, (o2_percent - 3.0)) * 0.8
        scaling_loss = degradation * 15.0
        efficiency = 90.0 - stack_loss - excess_air_loss - scaling_loss
        return max(min(efficiency, 94.0), 45.0)

    def tick_normal(self):
        """Normal operation with minor disturbances"""
        s = self.state

        # Pressure: controlled around setpoint with small disturbances
        pressure_disturbance = np.random.normal(0, 0.08)
        s.steam_pressure = s.steam_pressure_setpoint + pressure_disturbance
        s.steam_pressure = self.lag_filter(
            s.pressure_buffer, s.steam_pressure, 0.75
        )

        # Temperature follows pressure (steam tables)
        sat_temp = self.steam_table_approx(s.steam_pressure)
        superheat = 5.0 + np.random.normal(0, 0.5)
        s.steam_temperature = sat_temp + superheat
        s.steam_temperature = self.lag_filter(
            s.temp_buffer, s.steam_temperature, 0.85
        )

        # Steam flow: normal range with load variations
        load_variation = math.sin(self.state.tick * 0.05) * 80
        s.steam_flow = 2300 + load_variation + np.random.normal(0, 25)

        # Drum level: maintained by feedwater control
        s.feedwater_flow = s.steam_flow + np.random.normal(0, 15)
        level_error = (s.feedwater_flow - s.steam_flow) * 0.1
        s.drum_level = s.drum_level_setpoint + level_error + np.random.normal(0, 3)

        # Feed water temperature
        s.feedwater_temp = 95.0 + np.random.normal(0, 1.2)

        # Combustion: air-fuel ratio maintained
        s.fuel_flow = 138.0 + np.random.normal(0, 1.5)
        s.air_flow = s.fuel_flow * 11.0 + np.random.normal(0, 8)
        s.o2_percent = 3.2 + np.random.normal(0, 0.15)

        # Flue gas temperature
        s.flue_gas_temp = 198 + np.random.normal(0, 2.5)
        s.flue_gas_temp = self.lag_filter(
            s.fluegas_buffer, s.flue_gas_temp, 0.9
        )

        # Safety
        s.flame_status = 1
        s.safety_valve = 0
        s.tube_health = 97.0 + np.random.normal(0, 0.1)

        # KPIs
        s.efficiency = self.calculate_efficiency(
            s.flue_gas_temp, s.o2_percent, 0.0
        )
        s.heat_rate = (s.fuel_flow * 35.5 * 1000) / max(s.steam_flow, 1)

    def tick_degrading(self, degradation):
        """
        Tube scaling degradation scenario.
        As scale builds on heat exchanger tubes:
        - Heat transfer efficiency drops
        - Need more fuel for same steam output
        - Flue gas temperature rises (heat going up stack)
        - Steam temperature drops slightly
        - Efficiency drops
        This is the MOST COMMON real boiler problem.
        """
        s = self.state
        s.degradation_factor = degradation

        # First simulate normal then apply degradation on top
        self.tick_normal()

        # Tube scaling effect on heat transfer
        # More fuel needed for same steam output
        scaling_fuel_penalty = degradation * 25.0
        s.fuel_flow += scaling_fuel_penalty

        # Air flow increases proportionally
        s.air_flow = s.fuel_flow * 11.0 + np.random.normal(0, 8)

        # O2 drifts up as combustion becomes less efficient
        s.o2_percent = 3.2 + degradation * 2.8 + np.random.normal(0, 0.2)

        # Flue gas temp rises significantly (heat going up stack)
        s.flue_gas_temp = (
            198 + degradation * 85 +
            np.random.normal(0, 3)
        )
        s.flue_gas_temp = self.lag_filter(
            s.fluegas_buffer, s.flue_gas_temp, 0.92
        )

        # Steam temp drops (less heat reaching steam)
        steam_temp_drop = degradation * 12.0
        s.steam_temperature -= steam_temp_drop

        # Pressure slightly affected
        s.steam_pressure = (
            s.steam_pressure_setpoint - degradation * 0.8 +
            np.random.normal(0, 0.1)
        )

        # Tube health degrades
        s.tube_health = max(97.0 - degradation * 52.0, 45.0)

        # Efficiency drops
        s.efficiency = self.calculate_efficiency(
            s.flue_gas_temp, s.o2_percent, degradation
        )

        # Heat rate rises (worse performance)
        s.heat_rate = (s.fuel_flow * 35.5 * 1000) / max(s.steam_flow, 1)

    def tick_critical(self, degradation):
        """
        Critical state — approaching failure.
        Drum level starts dropping.
        Safety valve may lift.
        """
        s = self.state
        self.tick_degrading(degradation)

        # Drum level drops (feedwater control struggling)
        level_drop = (degradation - 0.7) * 400
        s.drum_level = max(
            s.drum_level_setpoint - level_drop + np.random.normal(0, 8),
            50
        )

        # Safety valve lifts if pressure too high
        if s.steam_pressure > 13.5:
            s.safety_valve = 1
        else:
            s.safety_valve = 0

        # Pressure spikes occasionally
        if np.random.random() < 0.1:
            s.steam_pressure += np.random.uniform(0.5, 2.0)

    def tick_fault(self):
        """
        Fault state — flame failure / emergency shutdown.
        """
        s = self.state
        s.flame_status = 0
        s.fuel_flow = 0.0
        s.air_flow = 0.0
        s.steam_pressure = max(s.steam_pressure - 0.8, 0)
        s.steam_temperature = max(s.steam_temperature - 3.0, 20)
        s.steam_flow = max(s.steam_flow - 200, 0)
        s.drum_level = max(s.drum_level - 15, 0)
        s.flue_gas_temp = max(s.flue_gas_temp - 5, 20)
        s.o2_percent = 20.9  # atmospheric O2 when no combustion
        s.efficiency = 0.0
        s.tube_health = max(s.tube_health - 0.5, 0)

    def get_readings(self):
        """
        Return all sensor readings as a dict.
        Apply final noise layer on output.
        """
        s = self.state
        mode_names = {
            0: "NORMAL",
            1: "DEGRADING",
            2: "CRITICAL",
            3: "FAULT"
        }

        return {
            "timestamp": datetime.utcnow().isoformat(),
            "unit": "BOILER-01",
            "mode": mode_names.get(s.mode, "NORMAL"),
            "tags": {
                "steam_pressure":    round(self.gaussian_noise(s.steam_pressure, 0.005), 3),
                "steam_temperature": round(self.gaussian_noise(s.steam_temperature, 0.004), 2),
                "steam_flow":        round(self.gaussian_noise(s.steam_flow, 0.008), 1),
                "drum_level":        round(self.gaussian_noise(s.drum_level, 0.006), 1),
                "feedwater_flow":    round(self.gaussian_noise(s.feedwater_flow, 0.007), 1),
                "feedwater_temp":    round(self.gaussian_noise(s.feedwater_temp, 0.005), 2),
                "fuel_flow":         round(self.gaussian_noise(s.fuel_flow, 0.006), 2),
                "air_flow":          round(self.gaussian_noise(s.air_flow, 0.007), 1),
                "o2_percent":        round(self.gaussian_noise(s.o2_percent, 0.015), 3),
                "flue_gas_temp":     round(self.gaussian_noise(s.flue_gas_temp, 0.005), 2),
                "flame_status":      s.flame_status,
                "safety_valve":      s.safety_valve,
                "tube_health":       round(self.gaussian_noise(s.tube_health, 0.002), 2),
                "efficiency":        round(self.gaussian_noise(s.efficiency, 0.003), 2),
                "heat_rate":         round(self.gaussian_noise(s.heat_rate, 0.004), 1),
            },
            "degradation_factor": round(s.degradation_factor, 4),
            "tick": s.tick
        }

# ============================================================
# MQTT PUBLISHER
# ============================================================
class NexusMQTTPublisher:
    def __init__(self):
        self.client = mqtt.Client(client_id="nexus_boiler_engine")
        self.client.on_connect = self.on_connect
        self.client.on_disconnect = self.on_disconnect
        self.connected = False
        self.engine = BoilerPhysicsEngine()
        self.running = False

        # Demo scenario control
        self.scenario = "normal"
        self.scenario_tick = 0
        self.max_degradation_ticks = 30   # 30 seconds to reach full degradation

    def on_connect(self, client, userdata, flags, rc):
        if rc == 0:
            print(f"[{self.timestamp()}] ✓ Connected to Mosquitto broker")
            self.connected = True
            # Subscribe to control commands from dashboard
            self.client.subscribe("factory/pumphouse4/boiler/control/#")
            print(f"[{self.timestamp()}] ✓ Subscribed to control topics")
        else:
            print(f"[{self.timestamp()}] ✗ Connection failed: {rc}")

    def on_disconnect(self, client, userdata, rc):
        print(f"[{self.timestamp()}] ✗ Disconnected from broker")
        self.connected = False

    def timestamp(self):
        return datetime.now().strftime("%H:%M:%S")

    def publish_tag(self, topic, value):
        """Publish individual tag"""
        payload = json.dumps({
            "value": value,
            "timestamp": datetime.utcnow().isoformat(),
            "unit": "BOILER-01"
        })
        self.client.publish(topic, payload, qos=1, retain=False)

    def publish_all(self, readings):
        """Publish all tags individually + full payload"""
        tags = readings["tags"]

        # Individual topics (one value per topic)
        for tag_name, value in tags.items():
            if tag_name in TOPICS:
                self.publish_tag(TOPICS[tag_name], value)

        # Full payload on heartbeat topic
        self.client.publish(
            TOPICS["heartbeat"],
            json.dumps(readings),
            qos=1,
            retain=False
        )

        # Mode topic
        self.client.publish(
            TOPICS["mode"],
            readings["mode"],
            qos=1,
            retain=False
        )

    def run_scenario(self):
        """
        Runs the physics engine based on current scenario.
        Scenario progresses automatically over time.
        """
        s = self.engine.state
        s.tick = self.scenario_tick

        if self.scenario == "normal":
            s.mode = 0
            self.engine.tick_normal()

        elif self.scenario == "degrading":
            s.mode = 1
            # Degradation starts at 0.05 so effect is immediately visible,
            # then grows linearly over max_degradation_ticks to 0.7
            degradation = min(
                0.05 + (self.scenario_tick / self.max_degradation_ticks) * 0.65,
                0.7
            )
            self.engine.tick_degrading(degradation)

        elif self.scenario == "critical":
            s.mode = 2
            degradation = 0.7 + min(
                (self.scenario_tick / 60) * 0.3,
                0.3
            )
            self.engine.tick_critical(degradation)

        elif self.scenario == "fault":
            s.mode = 3
            self.engine.tick_fault()

        self.scenario_tick += 1

    def publish_alert(self, severity, message, tag, value, threshold):
        """Publish structured alert"""
        alert = {
            "timestamp": datetime.utcnow().isoformat(),
            "severity": severity,
            "message": message,
            "tag": tag,
            "value": value,
            "threshold": threshold,
            "unit": "BOILER-01"
        }
        self.client.publish(
            TOPICS["alerts"],
            json.dumps(alert),
            qos=2,
            retain=False
        )
        print(
            f"[{self.timestamp()}] "
            f"ALERT [{severity}] {message} | {tag}={value}"
        )

    def check_alarms(self, readings):
        """
        Check sensor values against alarm limits.
        Publishes structured alerts when limits exceeded.
        """
        tags = readings["tags"]

        # Drum level low-low alarm
        if tags["drum_level"] < 200:
            self.publish_alert(
                "CRITICAL",
                "Drum Level critically low — risk of dry firing",
                "drum_level",
                tags["drum_level"],
                200
            )
        elif tags["drum_level"] < 280:
            self.publish_alert(
                "HIGH",
                "Drum Level low — check feedwater supply",
                "drum_level",
                tags["drum_level"],
                280
            )

        # Steam pressure high alarm
        if tags["steam_pressure"] > 13.0:
            self.publish_alert(
                "CRITICAL",
                "Steam pressure high — safety valve may lift",
                "steam_pressure",
                tags["steam_pressure"],
                13.0
            )

        # Flue gas temp high (tube fouling indicator)
        if tags["flue_gas_temp"] > 240:
            self.publish_alert(
                "HIGH",
                "Flue gas temp elevated — possible tube fouling",
                "flue_gas_temp",
                tags["flue_gas_temp"],
                240
            )

        # O2 high (excess air, efficiency loss)
        if tags["o2_percent"] > 5.5:
            self.publish_alert(
                "MEDIUM",
                "Excess O2 in flue gas — combustion tuning required",
                "o2_percent",
                tags["o2_percent"],
                5.5
            )

        # Tube health low
        if tags["tube_health"] < 70:
            self.publish_alert(
                "HIGH",
                "Tube health index critical — inspection required",
                "tube_health",
                tags["tube_health"],
                70
            )

        # Flame failure
        if tags["flame_status"] == 0:
            self.publish_alert(
                "CRITICAL",
                "FLAME FAILURE — Emergency shutdown initiated",
                "flame_status",
                0,
                1
            )

    def print_status(self, readings):
        """Clean terminal output during demo"""
        tags = readings["tags"]
        mode = readings["mode"]
        deg = readings["degradation_factor"]

        print(f"\n{'='*60}")
        print(
            f"  BOILER-01 | {self.timestamp()} | "
            f"MODE: {mode} | DEG: {deg:.3f}"
        )
        print(f"{'='*60}")
        print(
            f"  Steam:    P={tags['steam_pressure']:.2f} bar  "
            f"T={tags['steam_temperature']:.1f}°C  "
            f"F={tags['steam_flow']:.0f} kg/hr"
        )
        print(
            f"  Water:    Level={tags['drum_level']:.0f}mm  "
            f"FW={tags['feedwater_flow']:.0f} kg/hr  "
            f"FWT={tags['feedwater_temp']:.1f}°C"
        )
        print(
            f"  Combust:  Fuel={tags['fuel_flow']:.1f} m³/hr  "
            f"O2={tags['o2_percent']:.2f}%  "
            f"FGT={tags['flue_gas_temp']:.1f}°C"
        )
        print(
            f"  Safety:   Flame={'ON' if tags['flame_status'] else 'OFF'}  "
            f"SV={'OPEN' if tags['safety_valve'] else 'CLOSED'}  "
            f"TubeHealth={tags['tube_health']:.1f}%"
        )
        print(
            f"  KPI:      Efficiency={tags['efficiency']:.1f}%  "
            f"HeatRate={tags['heat_rate']:.0f} kJ/kg"
        )
        print(f"{'='*60}")

    def start(self):
        """Connect and start publishing"""
        print(f"\n{'='*60}")
        print("  NEXUS OS — Boiler Synthetic Data Engine")
        print("  Physics-based MQTT Publisher v1.0")
        print(f"{'='*60}")
        print(f"  Broker: {BROKER_HOST}:{BROKER_PORT}")
        print(f"  Base topic: {BASE}")
        print(f"  Publish interval: {PUBLISH_INTERVAL}s")
        print(f"{'='*60}\n")

        self.client.connect(BROKER_HOST, BROKER_PORT, keepalive=60)
        self.client.loop_start()

        # Wait for connection
        timeout = 5
        while not self.connected and timeout > 0:
            time.sleep(0.5)
            timeout -= 0.5

        if not self.connected:
            print("ERROR: Could not connect to broker. Is Mosquitto running?")
            return

        self.running = True
        print(
            f"[{self.timestamp()}] Starting data stream — "
            f"scenario: {self.scenario}"
        )
        print(
            f"[{self.timestamp()}] "
            f"Commands: [n]ormal [d]egrade [c]ritical [f]ault [r]eset [q]uit\n"
        )

        # Start keyboard input thread
        input_thread = threading.Thread(
            target=self.handle_input,
            daemon=True
        )
        input_thread.start()

        # Main publish loop
        while self.running:
            self.run_scenario()
            readings = self.engine.get_readings()
            self.publish_all(readings)
            self.check_alarms(readings)
            self.print_status(readings)
            time.sleep(PUBLISH_INTERVAL)

    def handle_input(self):
        """
        Handle keyboard commands during demo.
        Press keys to switch scenarios in real-time.
        Reads from stdin in a separate thread.
        """
        import sys
        import select
        print("[INPUT] Press n/d/c/f/r/s/q then Enter to control simulation\n")
        sys.stdout.flush()
        while self.running:
            try:
                # Use select to avoid blocking forever on input()
                if select.select([sys.stdin], [], [], 0.5)[0]:
                    cmd = sys.stdin.readline().strip().lower()
                    if not cmd:
                        continue
                    if cmd == 'n':
                        self.scenario = "normal"
                        self.scenario_tick = 0
                        print(f"\n>>> Switched to NORMAL operation\n")
                        sys.stdout.flush()
                    elif cmd == 's':
                        self.scenario = "normal"
                        self.scenario_tick = 0
                        print(f"\n>>> STOPPED DEGRADATION — Switched to NORMAL operation\n")
                        sys.stdout.flush()
                    elif cmd == 'd':
                        self.scenario = "degrading"
                        self.scenario_tick = 0
                        print(f"\n>>> Switched to DEGRADING mode — watch efficiency drop\n")
                        sys.stdout.flush()
                    elif cmd == 'c':
                        self.scenario = "critical"
                        self.scenario_tick = 0
                        print(f"\n>>> Switched to CRITICAL mode — drum level dropping\n")
                        sys.stdout.flush()
                    elif cmd == 'f':
                        self.scenario = "fault"
                        self.scenario_tick = 0
                        print(f"\n>>> FAULT INJECTED — flame failure + ESD\n")
                        sys.stdout.flush()
                    elif cmd == 'r':
                        self.engine.state.reset()
                        self.scenario = "normal"
                        self.scenario_tick = 0
                        print(f"\n>>> System RESET — back to normal\n")
                        sys.stdout.flush()
                    elif cmd == 'q':
                        print(f"\n>>> Shutting down...\n")
                        sys.stdout.flush()
                        self.running = False
            except (EOFError, KeyboardInterrupt):
                break
            except Exception:
                pass

# ============================================================
# ENTRY POINT
# ============================================================
if __name__ == "__main__":
    publisher = NexusMQTTPublisher()
    publisher.start()