# Final project. 23B031056 Abdimutalipov Zhaxylyk, 23B030302 Kydyrbek Yerkezhan
# terraform describes what must be in the cluster: namespace, limits, password, our application

terraform {
  required_version = ">= 1.6"
  required_providers {
    kubernetes = { source = "hashicorp/kubernetes", version = "~> 2.35" }
    helm       = { source = "hashicorp/helm", version = "~> 2.17" }
    random     = { source = "hashicorp/random", version = "~> 3.6" }
  }
}

provider "kubernetes" {
  config_path = var.kubeconfig
}

provider "helm" {
  kubernetes {
    config_path = var.kubeconfig
  }
}

resource "kubernetes_namespace" "app" {
  metadata {
    name = var.namespace
  }
}

# the project cant eat all memory of the server
resource "kubernetes_resource_quota" "app" {
  metadata {
    name      = "limits"
    namespace = kubernetes_namespace.app.metadata[0].name
  }
  spec {
    hard = {
      "requests.memory" = "4Gi"
      "pods"            = "12"
    }
  }
}

resource "random_password" "db" {
  length  = 24
  special = false
}

resource "kubernetes_secret" "db" {
  metadata {
    name      = "odometer-db"
    namespace = kubernetes_namespace.app.metadata[0].name
  }
  data = {
    password = random_password.db.result
  }
}

resource "helm_release" "odometer" {
  name      = "odometer"
  chart     = "${path.module}/../chart"
  namespace = kubernetes_namespace.app.metadata[0].name
  atomic    = true # if the new version is not healthy, helm returns the old one
  timeout   = 300

  set {
    name  = "image.repository"
    value = var.image_repository
  }
  set {
    name  = "image.tag"
    value = var.image_tag
    type  = "string"
  }

  depends_on = [kubernetes_secret.db, kubernetes_resource_quota.app]
}
