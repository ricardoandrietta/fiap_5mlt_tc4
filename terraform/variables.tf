# =============================================================================
# Digital Ocean API Token
# =============================================================================

variable "do_token" {
  description = "Digital Ocean API token"
  type        = string
  sensitive   = true
}

# =============================================================================
# Droplet Configuration
# =============================================================================

variable "droplet_name" {
  description = "Name of the Droplet"
  type        = string
  default     = "lstm-stock-predictor"
}

variable "region" {
  description = "Digital Ocean region"
  type        = string
  default     = "nyc1"

  validation {
    condition = contains([
      "nyc1", "nyc2", "nyc3",
      "sfo1", "sfo2", "sfo3",
      "ams2", "ams3",
      "sgp1",
      "lon1",
      "fra1",
      "tor1",
      "blr1",
      "syd1"
    ], var.region)
    error_message = "Invalid Digital Ocean region."
  }
}

variable "size" {
  description = "Droplet size (slug)"
  type        = string
  default     = "s-2vcpu-4gb"

  # Common sizes:
  # s-1vcpu-1gb   - $6/month  (Basic)
  # s-1vcpu-2gb   - $12/month
  # s-2vcpu-2gb   - $18/month
  # s-2vcpu-4gb   - $24/month (Recommended for this app)
  # s-4vcpu-8gb   - $48/month
  # s-8vcpu-16gb  - $96/month
}

variable "image" {
  description = "Droplet image (OS)"
  type        = string
  default     = "ubuntu-24-04-x64"
}

# =============================================================================
# SSH Configuration
# =============================================================================

variable "ssh_key_name" {
  description = "Name of the SSH key in Digital Ocean"
  type        = string
  default     = ""
}

variable "ssh_public_key_path" {
  description = "Path to SSH public key file (used if ssh_key_name is empty)"
  type        = string
  default     = "~/.ssh/id_rsa.pub"
}

# =============================================================================
# Application Configuration
# =============================================================================

variable "app_domain" {
  description = "Domain name for the application (optional)"
  type        = string
  default     = ""
}

variable "enable_monitoring" {
  description = "Enable Digital Ocean monitoring agent"
  type        = bool
  default     = true
}

variable "enable_backups" {
  description = "Enable weekly backups (adds 20% to cost)"
  type        = bool
  default     = false
}

variable "enable_ipv6" {
  description = "Enable IPv6"
  type        = bool
  default     = true
}

# =============================================================================
# Firewall Configuration
# =============================================================================

variable "allowed_ssh_ips" {
  description = "List of IPs allowed to SSH (CIDR notation). Use 0.0.0.0/0 for any."
  type        = list(string)
  default     = ["0.0.0.0/0"]
}

# =============================================================================
# Tags
# =============================================================================

variable "tags" {
  description = "Tags to apply to resources"
  type        = list(string)
  default     = ["lstm-stock-predictor", "fiap", "ml"]
}

variable "environment" {
  description = "Environment name"
  type        = string
  default     = "production"

  validation {
    condition     = contains(["development", "staging", "production"], var.environment)
    error_message = "Environment must be development, staging, or production."
  }
}
