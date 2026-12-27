"""FastAPI SCADA Triage Gateway wrapping vLLM Multi-LoRA + Deterministic Guardrail."""

import json
import os
import time
from fastapi import FastAPI, HTTPException
from openai import OpenAI
from opentelemetry import metrics
from opentelemetry.sdk.metrics import MeterProvider
from pydantic import BaseModel

from src.dataset_gen import SYSTEM_PROMPT
from src.guardrail import ScadaTriage, apply_safety_guardrail

VLLM_BASE_URL = os.getenv("VLLM_BASE_URL", "[http://127.0.0.1:8000/v1](http://127.0.0.1:8000/v1)")
VLLM_MODEL = os.getenv("VLLM_MODEL", "scada-v2")

metrics.set_meter_provider(MeterProvider())
meter = metrics.get_meter("scada.triage.gateway")
req_counter = meter.create_counter("scada_triage_requests_total")
override_counter = meter.create_counter("scada_guardrail_overrides_total")
latency_hist = meter.create_histogram("scada_triage_latency_seconds")

client = OpenAI(base_url=VLLM_BASE_URL, api_key=os.getenv("VLLM_API_KEY", "not-needed"))
app = FastAPI(title="SCADA SLM Triage Gateway (vLLM + Deterministic Sandwich)")

SCHEMA_FMT = {
    "type": "json_schema",
    "json_schema": {
        "name": "scada_triage",
        "schema": ScadaTriage.model_json_schema(),
    },
}


class AlarmRequest(BaseModel):
    alarm_log: str
    model: str | None = None


class AlarmResponse(BaseModel):
    triage: ScadaTriage
    guardrail_overrides: list[str]
    model_used: str
    latency_sec: float


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "vllm_base_url": VLLM_BASE_URL, "default_model": VLLM_MODEL}


@app.post("/triage", response_model=AlarmResponse)
def triage_alarm(req: AlarmRequest) -> AlarmResponse:
    model_id = req.model or VLLM_MODEL
    t0 = time.perf_counter()
    try:
        resp = client.chat.completions.create(
            model=model_id,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": req.alarm_log},
            ],
            temperature=0.0,
            max_tokens=220,
            response_format=SCHEMA_FMT,
        )
        raw = (resp.choices[0].message.content or "").strip()
        parsed = json.loads(raw)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"vLLM inference failed: {exc}") from exc

    fixed, overrides = apply_safety_guardrail(req.alarm_log, parsed)
    validated = ScadaTriage.model_validate(fixed)
    dt = round(time.perf_counter() - t0, 3)

    req_counter.add(1, {"model": model_id, "subsystem": validated.subsystem})
    latency_hist.record(dt, {"model": model_id})
    if overrides:
        override_counter.add(1, {"model": model_id, "subsystem": validated.subsystem})

    return AlarmResponse(
        triage=validated,
        guardrail_overrides=overrides,
        model_used=model_id,
        latency_sec=dt,
    )
