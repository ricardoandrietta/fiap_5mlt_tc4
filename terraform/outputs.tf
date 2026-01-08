# =============================================================================
# Droplet Outputs
# =============================================================================

output "droplet_id" {
  description = "ID of the Droplet"
  value       = digitalocean_droplet.app.id
}

output "droplet_name" {
  description = "Name of the Droplet"
  value       = digitalocean_droplet.app.name
}

output "droplet_ip" {
  description = "Public IPv4 address of the Droplet"
  value       = digitalocean_droplet.app.ipv4_address
}

output "droplet_ipv6" {
  description = "Public IPv6 address of the Droplet"
  value       = var.enable_ipv6 ? digitalocean_droplet.app.ipv6_address : null
}

output "droplet_region" {
  description = "Region of the Droplet"
  value       = digitalocean_droplet.app.region
}

output "droplet_size" {
  description = "Size of the Droplet"
  value       = digitalocean_droplet.app.size
}

output "droplet_price_monthly" {
  description = "Monthly price of the Droplet"
  value       = digitalocean_droplet.app.price_monthly
}

# =============================================================================
# Reserved IP Output
# =============================================================================

output "reserved_ip" {
  description = "Reserved IP address (if domain is configured)"
  value       = var.app_domain != "" ? digitalocean_reserved_ip.app[0].ip_address : null
}

# =============================================================================
# Access URLs
# =============================================================================

output "api_url" {
  description = "URL to access the API"
  value       = "http://${digitalocean_droplet.app.ipv4_address}:8000"
}

output "swagger_url" {
  description = "URL to access the Swagger documentation"
  value       = "http://${digitalocean_droplet.app.ipv4_address}:8000/docs"
}

output "signoz_url" {
  description = "URL to access SigNoz UI"
  value       = "http://${digitalocean_droplet.app.ipv4_address}:8080"
}

# =============================================================================
# SSH Command
# =============================================================================

output "ssh_command" {
  description = "SSH command to connect to the Droplet"
  value       = "ssh root@${digitalocean_droplet.app.ipv4_address}"
}

# =============================================================================
# Deployment Commands
# =============================================================================

output "deployment_instructions" {
  description = "Instructions to deploy the application"
  value       = <<-EOT

    ============================================================
    LSTM Stock Predictor - Deployment Instructions
    ============================================================

    1. SSH into the server:
       ${output.ssh_command.value}

    2. Clone the repository:
       cd /opt/lstm-stock-predictor
       git clone https://github.com/YOUR_REPO/fiap_5mlt_tc4.git .

    3. Create environment file:
       cp .env.example .env
       nano .env  # Edit with your settings

    4. Start the application:
       docker compose up -d

    5. Check status:
       docker compose ps

    ============================================================
    Access Points:
    - API:     ${output.api_url.value}
    - Swagger: ${output.swagger_url.value}
    - SigNoz:  ${output.signoz_url.value}
    ============================================================

  EOT
}
