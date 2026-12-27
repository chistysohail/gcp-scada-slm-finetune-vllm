# Scale-to-Zero Cloud Run L4 GPU Blueprint for vLLM Multi-LoRA Serving

resource "google_artifact_registry_repository" "slm_repo" {
  location      = var.region
  repository_id = "scada-slm-vllm"
  description   = "Container registry for SCADA vLLM Multi-LoRA and Deterministic Gateway"
  format        = "DOCKER"
}

resource "google_service_account" "vllm_runtime" {
  account_id   = "sa-scada-vllm-runtime"
  display_name = "SCADA vLLM Cloud Run L4 Runtime SA"
}

resource "google_artifact_registry_repository_iam_member" "vllm_pull" {
  project    = var.project_id
  location   = google_artifact_registry_repository.slm_repo.location
  repository = google_artifact_registry_repository.slm_repo.name
  role       = "roles/artifactregistry.reader"
  member     = "serviceAccount:${google_service_account.vllm_runtime.email}"
}

resource "google_cloud_run_v2_service" "vllm_scada" {
  name                = var.service_name
  location            = var.region
  ingress             = "INGRESS_TRAFFIC_INTERNAL_ONLY"
  deletion_protection = false

  template {
    service_account                  = google_service_account.vllm_runtime.email
    timeout                          = "300s"
    max_instance_request_concurrency = 16
    gpu_zonal_redundancy_disabled    = true

    scaling {
      min_instance_count = 0
      max_instance_count = var.max_instances
    }

    node_selector {
      accelerator = "nvidia-l4"
    }

    containers {
      image = "${var.region}-docker.pkg.dev/${var.project_id}/${google_artifact_registry_repository.slm_repo.repository_id}/vllm-scada:latest"

      ports {
        container_port = 8000
      }

      resources {
        limits = {
          cpu              = "4"
          memory           = "16Gi"
          "nvidia.com/gpu" = "1"
        }
        startup_cpu_boost = true
      }

      startup_probe {
        http_get {
          path = "/health"
          port = 8000
        }
        initial_delay_seconds = 30
        period_seconds        = 10
        timeout_seconds       = 5
        failure_threshold     = 30
      }

      liveness_probe {
        http_get {
          path = "/health"
          port = 8000
        }
        period_seconds    = 30
        timeout_seconds   = 5
        failure_threshold = 3
      }
    }
  }
}
