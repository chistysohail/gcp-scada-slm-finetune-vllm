output "artifact_registry_url" {
  value = "${var.region}-docker.pkg.dev/${var.project_id}/${google_artifact_registry_repository.slm_repo.repository_id}"
}

output "cloud_run_vllm_uri" {
  value = google_cloud_run_v2_service.vllm_scada.uri
}
