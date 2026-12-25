variable "region" {
  type    = string
  default = "ap-south-1"
}

variable "master_type" {
  type    = string
  default = "t3.small" # 2 GB, k3s itself and the database
}

variable "worker_type" {
  type    = string
  default = "c7i-flex.large" # 4 GB, the API needs memory for the models
}

variable "workers" {
  type    = number
  default = 3
}

variable "admin_cidrs" {
  description = "who can use ssh, for example [\"203.0.113.10/32\"]"
  type        = list(string)
}

variable "public_key" {
  description = "file with the public ssh key"
  type        = string
}

variable "masters" {
  description = "1 or 3. with 3 masters one can die and the cluster is still managed"
  type        = number
  default     = 3
}
