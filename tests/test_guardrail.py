"""Unit tests for the Deterministic Sandwich OT safety guardrail & dataset."""

import random
from src.dataset_gen import make_sample
from src.guardrail import ScadaTriage, apply_safety_guardrail


def test_prv_floating_point_cliff_false_negative_caught():
    """Reproduces live Miss #29 (58.2 bar >= 58.0 bar) where SLM predicted HIGH/False."""
    log = "[PLANT-MTL-01/U4] PRV-312 SAFETY: Line pressure 58.2 bar (setpoint 40.0 bar); relief valve feedback stuck at 4% open."
    slm_pred = {
        "severity": "HIGH",
        "subsystem": "VALVE",
        "fault_code": "PRV_HIGH_PRESSURE_WARN",
        "requires_shutdown": False,
        "root_cause": "Pressure relief actuator binding preventing full pressure bleed-off.",
        "recommended_action": "Dispatch field tech to check pneumatic supply pressure.",
    }
    fixed, overrides = apply_safety_guardrail(log, slm_pred)
    assert fixed["severity"] == "CRITICAL"
    assert fixed["fault_code"] == "PRV_STUCK_OVERPRESSURE"
    assert fixed["requires_shutdown"] is True
    assert set(overrides) == {"severity", "fault_code", "requires_shutdown"}


def test_prv_floating_point_cliff_false_positive_caught():
    """Reproduces live Miss #1 (56.9 bar < 58.0 bar) where SLM predicted CRITICAL/True."""
    log = "[PLANT-WDS-02/U2] PRV-405 SAFETY: Line pressure 56.9 bar (setpoint 40.0 bar); relief valve feedback stuck at 9% open."
    slm_pred = {
        "severity": "CRITICAL",
        "subsystem": "VALVE",
        "fault_code": "PRV_STUCK_OVERPRESSURE",
        "requires_shutdown": True,
        "root_cause": "Pressure relief actuator binding.",
        "recommended_action": "Trigger ESD.",
    }
    fixed, overrides = apply_safety_guardrail(log, slm_pred)
    assert fixed["severity"] == "HIGH"
    assert fixed["fault_code"] == "PRV_HIGH_PRESSURE_WARN"
    assert fixed["requires_shutdown"] is False
    assert len(overrides) == 3


def test_guardrail_agrees_with_all_50_synthetic_test_samples():
    """Verifies guardrail enforces 100% policy alignment across all 6 subsystems."""
    for i in range(50):
        sample = make_sample(random.Random(9000 + i))
        log = sample["messages"][1]["content"]
        exp = sample["expected"]
        corrupted = dict(exp)
        corrupted["severity"] = "LOW"
        corrupted["fault_code"] = "UNKNOWN"
        corrupted["requires_shutdown"] = not exp["requires_shutdown"]

        fixed, _ = apply_safety_guardrail(log, corrupted)
        validated = ScadaTriage.model_validate(fixed)
        assert validated.severity == exp["severity"]
        assert validated.fault_code == exp["fault_code"]
        assert validated.requires_shutdown == exp["requires_shutdown"]
