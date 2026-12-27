<img width="1671" height="941" alt="gcp proj999" src="https://github.com/user-attachments/assets/68dcd457-ecec-41af-b038-4e3905882417" />

# gcp-scada-slm-finetune-vllm

**End-to-End Fine-Tuned 4B Industrial SCADA Triage SLM (`Qwen3-4B` QLoRA) + vLLM Multi-LoRA Serving + Deterministic Safety Guardrail + Scale-to-Zero Cloud Run L4 Terraform**

## Plain-English Overview

Industrial factories generate thousands of sensor and PLC alarms. Sending every alert to a giant cloud AI is expensive, slow during plant-wide alarm storms, and forces sensitive operational telemetry outside your factory perimeter. This project solves that with three simple building blocks:

* **Outside Consultant vs. On-Site Specialist (Fine-Tuned `Qwen3-4B`):** Calling a giant cloud AI for every factory alarm is like calling an expensive outside consultant and reading them the entire safety manual every time a warning light blinks. Training a compact local specialist (`Qwen3-4B` via QLoRA) bakes the plant's rules directly into the model—keeping data on-site and cutting costs **6x–9x** (`$407 -> $65` on Cloud Run / `$44` on GKE per 1M alarms).
* **Short-Order Cook (`vLLM` Continuous Batching):** Handling **16 alarms at once** on a single NVIDIA L4 GPU instead of one-by-one delivers a **12x speedup** during alarm storms (`135s -> 11.3s` for 50 alarms).
* **Mechanical Safety Fuse (Deterministic Sandwich):** Wrapping the AI in an instant, zero-latency math check on hard physical limits (like the `58.0 bar` pressure relief valve cliff) guarantees **100% safety accuracy** with zero missed shutdowns.

---

## Executive Summary

Industrial OT/SCADA alarm triage requires deterministic fault taxonomy, strict safety interlock accuracy, high batch throughput during alarm storms, and zero external data egress. This project fine-tunes a 4B Small Language Model ([`Qwen/Qwen3-4B-Instruct-2507`](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507)) via **Unsloth QLoRA**, serves it alongside the base model on a single **NVIDIA L4 GPU** using **vLLM Multi-LoRA (`--enable-lora`)** with guided JSON decoding, wraps it in a **Deterministic Sandwich** safety guardrail, and benchmarks accuracy, concurrency, and unit economics head-to-head against a managed frontier API (**Gemini 3.5 Flash-Lite**).

### Headline Verified Results

| Serving Configuration | Sample Size | Valid JSON | Exact Policy Acc | p50 / p95 Latency | Throughput | Avg Tokens (In / Out) | Measured Cost / 1M Alarms |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Base `Qwen3-4B` (vLLM `c=16`, L4)** | `50` | `100.0%` | `4.0%` | `4.46s` / `5.74s` | `2.99 req/s` | `—` | `$97.50` *(Cloud Run L4)* |
| **Policy-Prompted `gemini-3.5-flash-lite`** | `15` | `100.0%` | `73.3%` | `3.24s` / `4.26s` | `15 RPM` *(Free Tier)* | `297.3` / `127.2` | **`$407.19`** *(measured)* |
| **Fine-Tuned `scada-v2` (vLLM `c=1`, L4)** | `50` | `100.0%` | `94.0%` | `2.73s` / `2.94s` | `0.37 req/s` | `108.8` / `75.0` | `—` |
| **Fine-Tuned `scada-v2` (vLLM `c=16`, L4)** | `50` | `100.0%` | `92.0%` | `2.98s` / `3.27s` | `4.42 req/s` | `108.8` / `75.0` | **`$65.84`** *(Cloud Run L4)* |
| **Fine-Tuned `scada-v2` + Guardrail (vLLM `c=16`, L4)** | `50` | **`100.0%`** | **`100.0%`** | **`2.99s` / `3.26s`** | **`4.43 req/s` (`332.3 tok/s`)** | **`108.8` / `75.0`** | **`$65.84`** *(Cloud Run)* / **`$44.52`** *(GKE)* |

* **12.0x Continuous-Batching Speedup:** Scaling vLLM from `c=1` to `c=16` reduced 50-alarm wall time from **`135.04s` -> `11.28s`** (`0.37` -> **`4.43 req/s`** = **`266 RPM`** on one L4 GPU) with only `+0.32s` p95 latency overhead.
* **6.2x-9.1x Lower FinOps Unit Cost:** Fine-tuning eliminated ~189 input policy tokens and ~52 verbose output tokens per alarm vs. policy-prompted `gemini-3.5-flash-lite` (`$407.19` -> **`$65.84`** on scale-to-zero Cloud Run L4, or **`$44.52`** on sustained GKE L4).
* **Zero Missed Safety Shutdowns (`100.0%` Policy Accuracy):** Combining QLoRA specialization (`94%`) with a zero-overhead deterministic OT post-check closed every floating-point boundary miss.

---

## Architecture (Deterministic Sandwich over vLLM Multi-LoRA)

~~~text
SCADA / PLC / RTU Telemetry Alarm
        |
        v
+--------------------------------------------------------+
| FastAPI Triage Gateway (src/gateway_app.py)            |
| - OpenTelemetry metrics (latency, overrides, subsystem)|
| - Strict Pydantic JSON Schema enforcement              |
+--------------------------------------------------------+
        | OpenAI /v1/chat/completions (model="scada-v2")
        v
+--------------------------------------------------------+
| Self-Hosted vLLM Multi-LoRA (On-Site L4 or Private VPC)|
| - Base: Qwen/Qwen3-4B-Instruct-2507 (bfloat16)         |
| - Adapter: scada_qwen3_4b_lora_v2 (~130 MB, r=16)      |
| - Targets: On-Prem Edge GPU | GKE L4 | Cloud Run L4    |
| - Continuous batching (c=16 -> 4.43 req/s, 332 tok/s)  |
+--------------------------------------------------------+
        | Structured JSON Triage Draft
        v
+--------------------------------------------------------+
| Deterministic Safety Guardrail (src/guardrail.py)      |
| - Enforces hard OT trip interlocks (>=58.0 bar,        |
|   >=125% FLA, >=300ms PLC scan, >=9.0 mm/s RMS)        |
| - Corrects BPE decimal / bf16 batch-jitter flips (0 ms)|
+--------------------------------------------------------+
        |
        v
  Validated SCADA Incident JSON (100% Policy)
~~~

### Detailed Subsystem Breakdown (Training, Serving, Safety & GCP Ops)

```text
+-----------------------------------------------------------------------------------+
| A. OFFLINE TRAINING, QUANTIZATION & ARTIFACT PIPELINE (Google Colab Pro T4/L4)    |
|  - Synthetic SCADA Dataset (600 train / 50 held-out across 6 OT fault classes)    |
|  - PyTorch + Unsloth 4-bit QLoRA (bitsandbytes nf4, r=16, lora_alpha=16)          |
|  - PyTorch Compiler & VRAM Audit (torch.compile region check, gradient offload)   |
|  - Outputs saved to Google Drive: scada_qwen3_4b_lora_v2 (~130 MB) + JSON reports |
+-----------------------------------------------------------------------------------+
                                         |
                                         v  (LoRA adapter loaded at startup)
+-----------------------------------------------------------------------------------+
| B. ONLINE RUNTIME REQUEST PATH (On-Site L4 Edge GPU or Private GCP VPC)            |
|                                                                                   |
|  [SCADA / PLC / RTU Telemetry] ---> [FastAPI Gateway (src/gateway_app.py)]        |
|                                        |-- Pydantic ScadaTriage JSON Schema       |
|                                        |-- OpenTelemetry Traces & Metrics         |
|                                        v                                          |
|                                     [vLLM 0.36.0 Multi-LoRA Server (NVIDIA L4)]   |
|                                        |-- Base: Qwen/Qwen3-4B-Instruct-2507      |
|                                        |-- Adapter: scada-v2 (bfloat16, c=16)     |
|                                        |-- Continuous Batching (4.43 req/s)       |
|                                        v                                          |
|                                     [Deterministic Safety Guardrail]              |
|                                        |-- src/guardrail.py (0 ms regex/math)     |
|                                        |-- Hard OT cliffs: >=58.0 bar, >=125% FLA, |
|                                        |   >=300ms PLC scan, >=9.0 mm/s RMS       |
|                                        v                                          |
|                                     [Validated SCADA Incident JSON (100% Policy)] |
+-----------------------------------------------------------------------------------+
                                         ^
                                         |  (Provisioned & verified via)
+-----------------------------------------------------------------------------------+
| C. INFRASTRUCTURE, FINOPS & AUTOMATION PLANE                                      |
|  - Docker Images: docker/Dockerfile.vllm & docker/Dockerfile.gateway              |
|  - Terraform IaC (terraform/*.tf): Cloud Run L4 GPU (scale-to-zero, $0 idle)      |
|    and GKE L4 Node Pool ($44.52 - $65.84 per 1M alarms vs $325+ frontier API)     |
|  - Verification & CI: pytest unit suite (tests/test_guardrail.py) + 50-alarm eval |
+-----------------------------------------------------------------------------------+
```

### End-to-End Input & Execution Flow (Benchmark Replay vs. Live Plant Gateway)

Every alarm follows the exact same three-stage pipeline whether replaying synthetic alarm storms in Colab (`gcp_scada_vllm_benchmark.ipynb`) or receiving live plant events over HTTP (`src/gateway_app.py`):

1. Stage 1 — Alarm Input Ingestion (`scada_test.jsonl` or Live `POST /triage`):
   * Benchmark Replay: make_sample() in gcp_scada_slm_finetune.ipynb generates 600 training alarms (`scada_train.jsonl`) and 50 held-out test alarms (`scada_test.jsonl`) across 6 industrial fault classes (`vfd_overcurrent`, modbus_timeout, valve_pressure, bearing_vibration, plc_watchdog, `tank_level_drift`), e.g. "[REFINERY-NORTH-03/U6] PLC-1 CPU: OB1 scan cycle overrun 436ms (watchdog limit 250ms); I/O rack fault LED blinking."
   * Live Production: A PLC, SCADA historian, or Ignition/Node-RED webhook sends the raw alarm string to POST /triage in src/gateway_app.py.
2. Stage 2 — Concurrent Inference & Schema Enforcement (`vLLM` + `ScadaTriage`):
   * During the alarm-storm benchmark (`c=16`), run_vllm_bench() uses ThreadPoolExecutor(max_workers=16) to fire all 50 held-out alarms concurrently at the OpenAI-compatible vLLM endpoint (`model="scada-v2"`), with Pydantic's ScadaTriage json_schema guaranteeing 100% valid JSON structure.
3. Stage 3 — Deterministic Safety Post-Check (`apply_safety_guardrail` in `src/guardrail.py`):
   * Each JSON prediction (`pred`) and original raw alarm string (`log`) pass through apply_safety_guardrail(log, pred) in 0 ms. Hard numeric interlocks (`>= 58.0 bar`, >= 125% FLA, >= 300ms PLC scan, >= 9.0 mm/s RMS) override any borderline floating-point misses (catching all 4 edge cases in the 50-alarm benchmark to deliver 100.0% exact policy accuracy).

---

## Key Engineering Lessons Learned

1. **Sequence Packing Can Undertrain Sparse Numeric Thresholds (v1 -> v2):**
   Unsloth auto-packing compressed 600 short SCADA logs into just 60 steps in v1 — enough to learn the plant's JSON vocabulary (`Fault Code: 0% -> 60%`) and cut latency by 31%, but insufficient to learn exact threshold rules (`Severity: 40%`). Disabling packing (`packing=False`) and training 2 additional unpacked epochs (`150` steps, `318.1s`, final loss `0.0077`) lifted exact policy accuracy on the 50-alarm audit to **`94.0%`**, with **5 of 6 subsystems hitting `100%`**.
2. **Why Neural SLMs Need a Deterministic Interlock on Floating-Point Cliffs:**
   All 3 errors in the 50-alarm PyTorch audit occurred within **`1.1 bar`** of the `58.0 bar` PRV shutdown boundary (`56.9`, `58.7`, and `58.2 bar`), and batched `bfloat16` reduction jitter under vLLM `c=16` flipped 1 additional borderline case (`94% -> 92%`). Letting the SLM handle unstructured alarm parsing and remediation drafting while enforcing hard numeric thresholds deterministically in `src/guardrail.py` achieved **`100.0%` (`50/50`)** with zero added latency.

---

## Quick Verification (Local / Cloud Shell — $0 Cost)

~~~bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. Regenerate 600 train / 50 test synthetic SCADA alarms
python src/dataset_gen.py --out-dir data

# 2. Verify Deterministic Sandwich guardrail unit tests (including 58.0 bar cliff cases)
pytest -v

# 3. Validate scale-to-zero Cloud Run L4 GPU Terraform blueprint (no billable apply)
cd terraform && terraform init -backend=false && terraform validate
~~~

## Repository Structure

* `src/dataset_gen.py` — Deterministic synthetic SCADA/PLC alarm generator across 6 industrial subsystems.
* `src/train_qlora.py` — Reproducible Unsloth QLoRA training script (`r=16`, `packing=False`, `train_on_responses_only`).
* `src/guardrail.py` — Pydantic schema + deterministic OT interlock post-check.
* `src/gateway_app.py` — FastAPI inference gateway with vLLM OpenAI client and OpenTelemetry instrumentation.
* `tests/test_guardrail.py` — Unit tests reproducing live floating-point cliff misses and validating all 50 test alarms.
* `docker/Dockerfile.vllm` & `docker/Dockerfile.gateway` — Production containers for Multi-LoRA vLLM and the FastAPI gateway.
* `terraform/` — Scale-to-zero **Cloud Run L4 GPU** (`min_instance_count = 0`, `gpu_zonal_redundancy_disabled = true`) + Artifact Registry + least-privilege IAM.
* `docs/evidence/benchmark_summary.json` — Raw verified metrics from Phase 1 (T4 QLoRA) and Phase 2 (L4 vLLM + Gemini FinOps).
