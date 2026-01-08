# =============================================================================
# SSH Key
# =============================================================================

# Use existing SSH key or create new one
data "digitalocean_ssh_key" "existing" {
  count = var.ssh_key_name != "" ? 1 : 0
  name  = var.ssh_key_name
}

resource "digitalocean_ssh_key" "default" {
  count      = var.ssh_key_name == "" ? 1 : 0
  name       = "${var.droplet_name}-key"
  public_key = file(pathexpand(var.ssh_public_key_path))
}

locals {
  ssh_key_id = var.ssh_key_name != "" ? data.digitalocean_ssh_key.existing[0].id : digitalocean_ssh_key.default[0].id
}

# =============================================================================
# Droplet
# =============================================================================

resource "digitalocean_droplet" "app" {
  name     = var.droplet_name
  region   = var.region
  size     = var.size
  image    = var.image
  ssh_keys = [local.ssh_key_id]

  monitoring = var.enable_monitoring
  backups    = var.enable_backups
  ipv6       = var.enable_ipv6

  tags = concat(var.tags, [var.environment])

  # Cloud-init script to install Docker and Docker Compose
  user_data = <<-EOF
    #!/bin/bash
    set -e

    # Update system
    apt-get update
    apt-get upgrade -y

    # Install required packages
    apt-get install -y \
      apt-transport-https \
      ca-certificates \
      curl \
      gnupg \
      lsb-release \
      git \
      make

    # Install Docker
    curl -fsSL https://get.docker.com -o get-docker.sh
    sh get-docker.sh

    # Install Docker Compose plugin
    apt-get install -y docker-compose-plugin

    # Enable Docker service
    systemctl enable docker
    systemctl start docker

    # Create app directory
    mkdir -p /opt/lstm-stock-predictor
    chown -R root:root /opt/lstm-stock-predictor

    # Create swap file (useful for ML workloads)
    if [ ! -f /swapfile ]; then
      fallocate -l 4G /swapfile
      chmod 600 /swapfile
      mkswap /swapfile
      swapon /swapfile
      echo '/swapfile none swap sw 0 0' >> /etc/fstab
    fi

    # Configure Docker logging
    cat > /etc/docker/daemon.json <<DOCKER_EOF
    {
      "log-driver": "json-file",
      "log-opts": {
        "max-size": "50m",
        "max-file": "3"
      }
    }
    DOCKER_EOF

    systemctl restart docker

    # Install useful tools
    apt-get install -y htop ncdu

    # Set timezone
    timedatectl set-timezone UTC

    echo "Setup complete!" > /var/log/cloud-init-complete.log
  EOF

  lifecycle {
    create_before_destroy = true
  }
}

# =============================================================================
# Firewall
# =============================================================================

resource "digitalocean_firewall" "app" {
  name        = "${var.droplet_name}-firewall"
  droplet_ids = [digitalocean_droplet.app.id]

  # SSH access
  inbound_rule {
    protocol         = "tcp"
    port_range       = "22"
    source_addresses = var.allowed_ssh_ips
  }

  # HTTP
  inbound_rule {
    protocol         = "tcp"
    port_range       = "80"
    source_addresses = ["0.0.0.0/0", "::/0"]
  }

  # HTTPS
  inbound_rule {
    protocol         = "tcp"
    port_range       = "443"
    source_addresses = ["0.0.0.0/0", "::/0"]
  }

  # API (FastAPI)
  inbound_rule {
    protocol         = "tcp"
    port_range       = "8000"
    source_addresses = ["0.0.0.0/0", "::/0"]
  }

  # SigNoz UI
  inbound_rule {
    protocol         = "tcp"
    port_range       = "8080"
    source_addresses = ["0.0.0.0/0", "::/0"]
  }

  # OTEL Collector gRPC
  inbound_rule {
    protocol         = "tcp"
    port_range       = "4317"
    source_addresses = ["0.0.0.0/0", "::/0"]
  }

  # OTEL Collector HTTP
  inbound_rule {
    protocol         = "tcp"
    port_range       = "4318"
    source_addresses = ["0.0.0.0/0", "::/0"]
  }

  # ICMP (ping)
  inbound_rule {
    protocol         = "icmp"
    source_addresses = ["0.0.0.0/0", "::/0"]
  }

  # Allow all outbound traffic
  outbound_rule {
    protocol              = "tcp"
    port_range            = "1-65535"
    destination_addresses = ["0.0.0.0/0", "::/0"]
  }

  outbound_rule {
    protocol              = "udp"
    port_range            = "1-65535"
    destination_addresses = ["0.0.0.0/0", "::/0"]
  }

  outbound_rule {
    protocol              = "icmp"
    destination_addresses = ["0.0.0.0/0", "::/0"]
  }

  tags = var.tags
}

# =============================================================================
# Project (optional organization)
# =============================================================================

resource "digitalocean_project" "app" {
  name        = "LSTM Stock Predictor"
  description = "FIAP Deep Learning - Stock price prediction with LSTM"
  purpose     = "Machine Learning / AI"
  environment = var.environment
  resources   = [digitalocean_droplet.app.urn]
}

# =============================================================================
# Reserved IP (optional - for static IP)
# =============================================================================

resource "digitalocean_reserved_ip" "app" {
  count  = var.app_domain != "" ? 1 : 0
  region = var.region
}

resource "digitalocean_reserved_ip_assignment" "app" {
  count      = var.app_domain != "" ? 1 : 0
  ip_address = digitalocean_reserved_ip.app[0].ip_address
  droplet_id = digitalocean_droplet.app.id
}
