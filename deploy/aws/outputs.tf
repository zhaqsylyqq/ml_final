output "nodes" {
  value = { for name, node in aws_instance.node : name => "${node.public_ip} ${node.instance_type}" }
}
