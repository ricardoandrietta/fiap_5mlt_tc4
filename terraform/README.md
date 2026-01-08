# Terraform - Digital Ocean Infrastructure

This directory contains Terraform configurations to provision infrastructure on Digital Ocean for the LSTM Stock Predictor application.

## Prerequisites

1. **Terraform** (>= 1.0.0)
   ```bash
   # macOS
   brew install terraform

   # Ubuntu/Debian
   sudo apt-get update && sudo apt-get install -y gnupg software-properties-common
   wget -O- https://apt.releases.hashicorp.com/gpg | sudo gpg --dearmor -o /usr/share/keyrings/hashicorp-archive-keyring.gpg
   echo "deb [signed-by=/usr/share/keyrings/hashicorp-archive-keyring.gpg] https://apt.releases.hashicorp.com $(lsb_release -cs) main" | sudo tee /etc/apt/sources.list.d/hashicorp.list
   sudo apt-get update && sudo apt-get install terraform
   ```

2. **Digital Ocean Account**
   - Create an account at https://cloud.digitalocean.com
   - Generate an API token at https://cloud.digitalocean.com/account/api/tokens

3. **SSH Key**
   - Have an SSH key pair ready (`~/.ssh/id_rsa` and `~/.ssh/id_rsa.pub`)
   - Or generate one: `ssh-keygen -t rsa -b 4096`

## Quick Start

1. **Configure variables**
   ```bash
   cp terraform.tfvars.example terraform.tfvars
   # Edit terraform.tfvars with your Digital Ocean token and preferences
   ```

2. **Initialize Terraform**
   ```bash
   terraform init
   ```

3. **Preview changes**
   ```bash
   terraform plan
   ```

4. **Apply configuration**
   ```bash
   terraform apply
   ```

5. **Get outputs**
   ```bash
   terraform output
   ```

## Resources Created

| Resource | Description |
|----------|-------------|
| `digitalocean_droplet` | Ubuntu VM with Docker pre-installed |
| `digitalocean_firewall` | Firewall rules for SSH, HTTP, HTTPS, API ports |
| `digitalocean_ssh_key` | SSH key for access (if not using existing) |
| `digitalocean_project` | Project organization in DO console |
| `digitalocean_reserved_ip` | Static IP (optional, if domain is set) |

## Droplet Sizes

| Size | vCPUs | RAM | Price | Recommendation |
|------|-------|-----|-------|----------------|
| `s-1vcpu-1gb` | 1 | 1GB | $6/mo | Not recommended |
| `s-1vcpu-2gb` | 1 | 2GB | $12/mo | Minimum viable |
| `s-2vcpu-2gb` | 2 | 2GB | $18/mo | Development |
| `s-2vcpu-4gb` | 2 | 4GB | $24/mo | **Recommended** |
| `s-4vcpu-8gb` | 4 | 8GB | $48/mo | Production |
| `s-8vcpu-16gb` | 8 | 16GB | $96/mo | Heavy training |

## Firewall Ports

| Port | Service | Description |
|------|---------|-------------|
| 22 | SSH | Remote access |
| 80 | HTTP | Web traffic |
| 443 | HTTPS | Secure web traffic |
| 8000 | FastAPI | Application API |
| 8080 | SigNoz | Observability UI |
| 4317 | OTEL gRPC | Telemetry collector |
| 4318 | OTEL HTTP | Telemetry collector |

## Deployment After Provisioning

After `terraform apply` completes:

```bash
# 1. SSH into the server
ssh root@$(terraform output -raw droplet_ip)

# 2. Clone the repository
cd /opt/lstm-stock-predictor
git clone https://github.com/YOUR_REPO/fiap_5mlt_tc4.git .

# 3. Create environment file
cp .env.example .env
nano .env  # Configure your settings

# 4. Start the application
docker compose up -d

# 5. Verify
docker compose ps
curl http://localhost:8000/api/v1/health
```

## Useful Commands

```bash
# Show current state
terraform show

# Show specific output
terraform output droplet_ip
terraform output ssh_command

# Destroy infrastructure (careful!)
terraform destroy

# Format configuration files
terraform fmt

# Validate configuration
terraform validate

# Refresh state from remote
terraform refresh
```

## Environment Variables

Instead of using `terraform.tfvars`, you can use environment variables:

```bash
export TF_VAR_do_token="your_token_here"
export TF_VAR_region="nyc1"
export TF_VAR_size="s-2vcpu-4gb"

terraform apply
```

## Security Best Practices

1. **Never commit `terraform.tfvars`** - It contains your API token
2. **Restrict SSH access** - Set `allowed_ssh_ips` to your IP only
3. **Use strong SSH keys** - RSA 4096-bit or Ed25519
4. **Enable backups** - For production environments
5. **Use reserved IP** - For production with custom domain

## Troubleshooting

### "Error: Droplet creation failed"
- Check your API token has write permissions
- Verify the region supports the selected size
- Ensure you have available droplet quota

### "SSH connection refused"
- Wait 2-3 minutes for cloud-init to complete
- Check firewall allows SSH from your IP
- Verify SSH key is correct

### "Cloud-init not complete"
- SSH into the droplet and check:
  ```bash
  cat /var/log/cloud-init-output.log
  cat /var/log/cloud-init-complete.log
  ```

## Cost Estimation

For a `s-2vcpu-4gb` droplet:
- Base: $24/month
- Backups (+20%): +$4.80/month
- Reserved IP: +$4/month (if unused)
- **Total**: ~$24-33/month

## Files

```
terraform/
├── providers.tf          # Provider configuration
├── variables.tf          # Input variables
├── main.tf              # Main resources
├── outputs.tf           # Output values
├── terraform.tfvars.example  # Example variables (copy to terraform.tfvars)
├── .gitignore           # Git ignore for sensitive files
└── README.md            # This file
```
