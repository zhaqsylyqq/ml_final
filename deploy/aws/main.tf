# Final project. 23B031056 Abdimutalipov Zhaxylyk, 23B030302 Kydyrbek Yerkezhan
# servers in AWS for the k3s cluster, 2 pools: 3 small masters and 3 workers
# the only open port is ssh, and only for our address. visitors come through the cloudflare tunnel

terraform {
  required_version = ">= 1.6"
  required_providers {
    aws   = { source = "hashicorp/aws", version = "~> 6.0" }
    local = { source = "hashicorp/local", version = "~> 2.5" }
  }
}

provider "aws" {
  region = var.region
  default_tags {
    tags = { Project = "odometer" }
  }
}

data "aws_ami" "ubuntu" {
  most_recent = true
  owners      = ["099720109477"] # Canonical
  filter {
    name   = "name"
    values = ["ubuntu/images/hvm-ssd-gp3/ubuntu-noble-24.04-amd64-server-*"]
  }
}

data "aws_ec2_instance_type_offerings" "zones" {
  location_type = "availability-zone"
  filter {
    name   = "instance-type"
    values = [var.worker_type]
  }
}

resource "aws_vpc" "main" {
  cidr_block           = "10.20.0.0/16"
  enable_dns_hostnames = true
  tags                 = { Name = "odometer" }
}

resource "aws_internet_gateway" "main" {
  vpc_id = aws_vpc.main.id
}

resource "aws_subnet" "main" {
  vpc_id                  = aws_vpc.main.id
  cidr_block              = "10.20.1.0/24"
  availability_zone       = sort(data.aws_ec2_instance_type_offerings.zones.locations)[0]
  map_public_ip_on_launch = true #trivy:ignore:AVD-AWS-0164 we need ssh, and a NAT gateway is too expensive for us
}

resource "aws_route_table" "main" {
  vpc_id = aws_vpc.main.id
  route {
    cidr_block = "0.0.0.0/0"
    gateway_id = aws_internet_gateway.main.id
  }
}

resource "aws_route_table_association" "main" {
  subnet_id      = aws_subnet.main.id
  route_table_id = aws_route_table.main.id
}

resource "aws_security_group" "nodes" {
  name        = "odometer-nodes"
  description = "ssh from our address, everything between the nodes"
  vpc_id      = aws_vpc.main.id
}

resource "aws_vpc_security_group_ingress_rule" "ssh" {
  for_each          = toset(var.admin_cidrs)
  security_group_id = aws_security_group.nodes.id
  cidr_ipv4         = each.value
  ip_protocol       = "tcp"
  from_port         = 22
  to_port           = 22
}

resource "aws_vpc_security_group_ingress_rule" "nodes" {
  security_group_id            = aws_security_group.nodes.id
  referenced_security_group_id = aws_security_group.nodes.id
  ip_protocol                  = "-1"
}

resource "aws_vpc_security_group_egress_rule" "all" {
  security_group_id = aws_security_group.nodes.id
  cidr_ipv4         = "0.0.0.0/0" #trivy:ignore:AVD-AWS-0104 servers download images and open the tunnel
  ip_protocol       = "-1"
}

resource "aws_key_pair" "admin" {
  key_name   = "odometer"
  public_key = file(var.public_key)
}

locals {
  nodes = merge(
    { master = var.first_master_type },
    { for i in range(2, var.masters + 1) : "master-${i}" => var.master_type },
    { for i in range(var.workers) : "worker-${i + 1}" => var.worker_type },
  )
}

resource "aws_instance" "node" {
  for_each               = local.nodes
  ami                    = data.aws_ami.ubuntu.id
  instance_type          = each.value
  subnet_id              = aws_subnet.main.id
  vpc_security_group_ids = [aws_security_group.nodes.id]
  key_name               = aws_key_pair.admin.key_name

  metadata_options {
    http_tokens                 = "required" # only the new metadata protocol
    http_put_response_hop_limit = 1          # pods cant read it
  }
  root_block_device {
    volume_type = "gp3"
    volume_size = 20
    encrypted   = true
  }
  lifecycle {
    ignore_changes = [ami] # a new ubuntu image must not recreate our servers
  }
  tags = { Name = "odometer-${each.key}" }
}

# ansible takes the addresses from this file
resource "local_file" "inventory" {
  filename        = "${path.module}/../ansible/inventory.ini"
  file_permission = "0600"
  content = templatefile("${path.module}/inventory.tftpl", {
    masters = { for name, node in aws_instance.node : name => node if startswith(name, "master") }
    workers = { for name, node in aws_instance.node : name => node if startswith(name, "worker") }
  })
}
