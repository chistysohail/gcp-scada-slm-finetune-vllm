variable "project_id" {
  description = "GCP Project ID"
  type        = string
}

variable "region" {
  description = "GCP region supporting Cloud Run L4 GPUs"
  type        = string
  default     = "us-central1"
}

variable "service_name" {
  description = "Cloud Run GPU service name for vLLM Multi-LoRA inference"
  type        = string
  default     = "scada-vllm-l4"
}

variable "max_instances" {
  description = "Hard FinOps cap on concurrent L4 GPU instances"
  type        = number
  default     = 2
}
