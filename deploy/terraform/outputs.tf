output "namespace" {
  value = kubernetes_namespace.app.metadata[0].name
}

output "release" {
  value = "${helm_release.odometer.name}, image ${var.image_repository}:${var.image_tag}"
}
