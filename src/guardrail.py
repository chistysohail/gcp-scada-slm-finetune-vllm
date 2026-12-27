"""Deterministic Sandwich OT Safety Guardrail."""

import re
from typing import Any, Literal
from pydantic import BaseModel


class ScadaTriage(BaseModel):
    severity: Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]
    subsystem: Literal["VFD", "COMMS", "VALVE", "COMPRESSOR", "PLC", "SENSOR"]
    fault_code: str
    requires_shutdown: bool
    root_cause: str
    recommended_action: str


def apply_safety_guardrail(log: str, pred: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Validate and enforce hard numeric OT interlock thresholds."""
    fixed = dict(pred)
    overrides: dict[str, Any] | None = None

    if m := re.search(r"Line pressure ([\d.]+) bar", log):
        crit = float(m.group(1)) >= 58.0
        overrides = {
            "severity": "CRITICAL" if crit else "HIGH",
            "subsystem": "VALVE",
            "fault_code": "PRV_STUCK_OVERPRESSURE" if crit else "PRV_HIGH_PRESSURE_WARN",
            "requires_shutdown": crit,
        }
    elif m := re.search(r"Motor current (\d+)% FLA sustained for (\d+)s", log):
        crit = int(m.group(1)) >= 125 or int(m.group(2)) >= 10
        overrides = {
            "severity": "CRITICAL" if crit else "HIGH",
            "subsystem": "VFD",
            "fault_code": "VFD_OVERCURRENT_TRIP" if crit else "VFD_OVERCURRENT_WARN",
            "requires_shutdown": crit,
        }
    elif m := re.search(r"RMS velocity ([\d.]+) mm/s.*lube temp (\d+)C", log):
        crit = float(m.group(1)) >= 9.0 or int(m.group(2)) >= 95
        overrides = {
            "severity": "CRITICAL" if crit else "MEDIUM",
            "subsystem": "COMPRESSOR",
            "fault_code": "BEARING_SEVERE_VIBRATION" if crit else "BEARING_EARLY_WEAR",
            "requires_shutdown": crit,
        }
    elif m := re.search(r"scan cycle overrun (\d+)ms", log):
        crit = int(m.group(1)) >= 300
        overrides = {
            "severity": "CRITICAL" if crit else "HIGH",
            "subsystem": "PLC",
            "fault_code": "PLC_WATCHDOG_FAULT" if crit else "PLC_SCAN_OVERRUN",
            "requires_shutdown": crit,
        }
    elif m := re.search(r"\((\d+) consecutive retries", log):
        crit = int(m.group(1)) >= 6
        overrides = {
            "severity": "HIGH" if crit else "MEDIUM",
            "subsystem": "COMMS",
            "fault_code": "MODBUS_LINK_LOSS" if crit else "MODBUS_POLL_TIMEOUT",
            "requires_shutdown": False,
        }
    elif m := re.search(r"deviates by ([\d.]+)%", log):
        overrides = {
            "severity": "MEDIUM" if float(m.group(1)) >= 10.0 else "LOW",
            "subsystem": "SENSOR",
            "fault_code": "SENSOR_DRIFT_MISMATCH",
            "requires_shutdown": False,
        }

    changed_fields: list[str] = []
    if overrides:
        for key, expected_val in overrides.items():
            if fixed.get(key) != expected_val:
                fixed[key] = expected_val
                changed_fields.append(key)

    return fixed, changed_fields
