"""Synthetic SCADA/PLC industrial alarm dataset generator (600 train / 50 test)."""

import argparse
import json
import random
from pathlib import Path

SYSTEM_PROMPT = (
    "You are a SCADA/PLC industrial triage engine. Analyze the raw telemetry alarm log "
    "and respond ONLY with a valid JSON object matching keys: "
    "severity, subsystem, fault_code, requires_shutdown, root_cause, recommended_action."
)

SITES = ["PLANT-MTL-01", "PLANT-WDS-02", "REFINERY-NORTH-03", "PIPELINE-STN-07"]


def make_sample(rng: random.Random) -> dict:
    site = rng.choice(SITES)
    unit = f"U{rng.randint(1, 9)}"
    scenario = rng.choice([
        "vfd_overcurrent",
        "modbus_timeout",
        "valve_pressure",
        "bearing_vibration",
        "plc_watchdog",
        "tank_level_drift",
    ])

    if scenario == "vfd_overcurrent":
        tag = f"VFD-{rng.randint(101, 499)}"
        pct = rng.randint(105, 148)
        dur = rng.randint(2, 18)
        critical = pct >= 125 or dur >= 10
        log = f"[{site}/{unit}] {tag} ALARM: Motor current {pct}% FLA sustained for {dur}s; DC bus 642V."
        target = {
            "severity": "CRITICAL" if critical else "HIGH",
            "subsystem": "VFD",
            "fault_code": "VFD_OVERCURRENT_TRIP" if critical else "VFD_OVERCURRENT_WARN",
            "requires_shutdown": critical,
            "root_cause": "Mechanical binding or overload on driven motor shaft exceeding rated FLA.",
            "recommended_action": (
                "Execute controlled motor stop and inspect coupling/load before reset."
                if critical
                else "Reduce speed setpoint by 15% and monitor motor winding temperature."
            ),
        }

    elif scenario == "modbus_timeout":
        tag = f"RTU-{rng.randint(10, 89)}"
        retries = rng.randint(2, 12)
        latency = rng.randint(1800, 6500)
        critical = retries >= 6
        log = (
            f"[{site}/{unit}] {tag} COMMS: Modbus TCP poll timeout on "
            f"10.24.{rng.randint(1, 9)}.{rng.randint(10, 90)}:502 "
            f"({retries} consecutive retries, last RTT {latency}ms)."
        )
        target = {
            "severity": "HIGH" if critical else "MEDIUM",
            "subsystem": "COMMS",
            "fault_code": "MODBUS_LINK_LOSS" if critical else "MODBUS_POLL_TIMEOUT",
            "requires_shutdown": False,
            "root_cause": "Intermittent fieldbus switch latency or dropped Modbus TCP session at RTU.",
            "recommended_action": (
                "Fail over to secondary SCADA polling path and inspect managed Ethernet switch port."
                if critical
                else "Log transient poll timeout and verify RTU keepalive timers."
            ),
        }

    elif scenario == "valve_pressure":
        tag = f"PRV-{rng.randint(200, 599)}"
        bar = round(rng.uniform(42.0, 68.5), 1)
        pos = rng.randint(0, 15)
        critical = bar >= 58.0
        log = (
            f"[{site}/{unit}] {tag} SAFETY: Line pressure {bar} bar (setpoint 40.0 bar); "
            f"relief valve feedback stuck at {pos}% open."
        )
        target = {
            "severity": "CRITICAL" if critical else "HIGH",
            "subsystem": "VALVE",
            "fault_code": "PRV_STUCK_OVERPRESSURE" if critical else "PRV_HIGH_PRESSURE_WARN",
            "requires_shutdown": critical,
            "root_cause": "Pressure relief actuator binding preventing full pressure bleed-off.",
            "recommended_action": (
                "Trigger ESD upstream isolation valve and depressurize header immediately."
                if critical
                else "Dispatch field tech to check pneumatic supply pressure and valve positioner."
            ),
        }

    elif scenario == "bearing_vibration":
        tag = f"CMP-{rng.randint(11, 45)}"
        rms = round(rng.uniform(4.6, 12.8), 2)
        temp = rng.randint(68, 108)
        critical = rms >= 9.0 or temp >= 95
        log = (
            f"[{site}/{unit}] {tag} DSP-VIB: Drive-end bearing RMS velocity {rms} mm/s "
            f"(1x/2x harmonic spike); lube temp {temp}C."
        )
        target = {
            "severity": "CRITICAL" if critical else "MEDIUM",
            "subsystem": "COMPRESSOR",
            "fault_code": "BEARING_SEVERE_VIBRATION" if critical else "BEARING_EARLY_WEAR",
            "requires_shutdown": critical,
            "root_cause": "Bearing race degradation or shaft misalignment indicated by elevated RMS harmonics.",
            "recommended_action": (
                "Shut down compressor train to prevent rotor seizure and schedule bearing replacement."
                if critical
                else "Schedule vibration spectrum analysis and oil sample check during next maintenance window."
            ),
        }

    elif scenario == "plc_watchdog":
        tag = f"PLC-{rng.randint(1, 12)}"
        scan = rng.randint(160, 480)
        critical = scan >= 300
        log = (
            f"[{site}/{unit}] {tag} CPU: OB1 scan cycle overrun {scan}ms "
            f"(watchdog limit 250ms); I/O rack fault LED blinking."
        )
        target = {
            "severity": "CRITICAL" if critical else "HIGH",
            "subsystem": "PLC",
            "fault_code": "PLC_WATCHDOG_FAULT" if critical else "PLC_SCAN_OVERRUN",
            "requires_shutdown": critical,
            "root_cause": "Infinite loop, blocking HMI comm task, or failing backplane I/O module delaying scan cycle.",
            "recommended_action": (
                "Place affected control loop in safe manual hold and fail over to standby PLC CPU."
                if critical
                else "Capture PLC diagnostic buffer and audit non-critical polling blocks."
            ),
        }

    else:
        tag = f"LT-{rng.randint(301, 799)}"
        delta = round(rng.uniform(3.5, 18.0), 1)
        log = (
            f"[{site}/{unit}] {tag} INSTR: Radar level transmitter reading deviates by {delta}% "
            f"vs redundant DP cell; 4-20mA loop noise detected."
        )
        target = {
            "severity": "MEDIUM" if delta >= 10.0 else "LOW",
            "subsystem": "SENSOR",
            "fault_code": "SENSOR_DRIFT_MISMATCH",
            "requires_shutdown": False,
            "root_cause": "Transmitter calibration drift or ground-loop interference on analog 4-20mA signal.",
            "recommended_action": "Switch control loop to redundant DP transmitter and issue instrument calibration ticket.",
        }

    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": log},
            {"role": "assistant", "content": json.dumps(target)},
        ],
        "expected": target,
    }


def generate_datasets(out_dir: Path, n_train: int = 600, n_test: int = 50) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    train_data = [make_sample(random.Random(1000 + i)) for i in range(n_train)]
    test_data = [make_sample(random.Random(9000 + i)) for i in range(n_test)]

    with (out_dir / "scada_train.jsonl").open("w") as f:
        for row in train_data:
            f.write(json.dumps({"messages": row["messages"]}) + "\n")

    with (out_dir / "scada_test.jsonl").open("w") as f:
        for row in test_data:
            f.write(json.dumps(row) + "\n")

    print(f"Generated {len(train_data)} train and {len(test_data)} test samples in {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=Path("data"))
    parser.add_argument("--train", type=int, default=600)
    parser.add_argument("--test", type=int, default=50)
    args = parser.parse_args()
    generate_datasets(args.out_dir, args.train, args.test)
