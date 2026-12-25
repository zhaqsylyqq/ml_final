variable "kubeconfig" {
  description = "file with the address and keys of the cluster"
  type        = string
}

variable "namespace" {
  type    = string
  default = "odometer"
}

variable "image_repository" {
  type    = string
  default = "ghcr.io/zhaqsylyqq/ml_final"
}

variable "image_tag" {
  description = "first 7 letters of the commit, CI makes such tags"
  type        = string
  default     = "latest"
}
