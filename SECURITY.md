# 🔒 Security Policy

## 📋 Supported Versions

We actively maintain security updates for the following versions:

| Version | Supported          |
| ------- | ------------------ |
| 1.0.x   | ✅                |
| < 1.0   | ❌                |

## 🚨 Reporting a Vulnerability

If you discover a security vulnerability in this project, please report it responsibly. We take security seriously and appreciate your help in keeping our users safe.

### 📧 How to Report

**Please report security vulnerabilities by creating a private GitHub issue.**

To report a security vulnerability:

1. Go to the [Issues](https://github.com/YOUR_USERNAME/fiap_5mlt_tc4/issues) page
2. Click "New Issue"
3. Select "Security Vulnerability" from the issue templates (if available)
4. Provide detailed information about the vulnerability
5. Mark the issue as private/confidential if your GitHub plan supports it

**Response Time**: We aim to acknowledge reports within 48 hours and provide a more detailed response within 7 days indicating our next steps.

### 🔍 What to Include

When reporting a security vulnerability, please include:

1. **Description**: A clear description of the vulnerability
2. **Impact**: What an attacker could achieve by exploiting this vulnerability
3. **Steps to Reproduce**: Detailed steps to reproduce the issue
4. **Proof of Concept**: If possible, include a proof of concept
5. **Environment**: Version, operating system, and any other relevant details
6. **Contact Information**: How we can reach you for follow-up questions

### 📝 Our Process

1. **Acknowledgment**: We'll acknowledge receipt within 48 hours
2. **Investigation**: We'll investigate and validate the vulnerability
3. **Updates**: We'll provide regular updates on our progress
4. **Fix**: We'll develop and test a fix
5. **Disclosure**: We'll coordinate disclosure with you
6. **Public Release**: We'll release the fix and security advisory

## 🛡️ Security Considerations

### 🤖 Machine Learning Security

This project implements stock price prediction using LSTM neural networks. We are aware of several ML-specific security concerns:

#### Adversarial Attacks
- **Model Evasion**: Attackers could craft inputs to manipulate predictions
- **Data Poisoning**: Malicious training data could compromise model accuracy
- **Model Inversion**: Attackers attempting to extract training data patterns

#### Mitigations
- Input validation and sanitization in the API layer
- Model validation against known adversarial inputs
- Regular model retraining with verified data sources
- Monitoring for anomalous prediction patterns

### 🌐 API Security

#### Authentication & Authorization
- API endpoints are currently open for development/demo purposes
- In production deployments, implement proper authentication
- Consider API key authentication or OAuth 2.0

#### Input Validation
- All API inputs are validated using Pydantic models
- File uploads are restricted to CSV format only
- Input size limits are enforced

#### Rate Limiting
- Implement rate limiting to prevent abuse
- Monitor for unusual request patterns

### 🐳 Container Security

#### Docker Security
- Use official Python base images
- Run containers as non-root user when possible
- Regularly update base images for security patches
- Scan images for vulnerabilities before deployment

#### Best Practices
```bash
# Scan Docker images for vulnerabilities
docker scan fiap-ml-eng-tc4:latest

# Run containers with security options
docker run --security-opt=no-new-privileges \
           --cap-drop=ALL \
           --read-only \
           fiap-ml-eng-tc4:latest
```

### 💾 Data Security

#### Data Privacy
- Stock data is publicly available from Yahoo Finance
- No personal identifiable information (PII) is processed
- Data is cached locally for performance but not persisted long-term

#### Data Transmission
- Use HTTPS in production deployments
- API responses contain only necessary prediction data
- Avoid logging sensitive information

### 📊 Monitoring & Logging

#### Security Monitoring
- Monitor for unusual API usage patterns
- Log authentication failures and suspicious activities
- Set up alerts for security-relevant events

#### ML Model Monitoring
- Track model performance degradation
- Monitor for adversarial input patterns
- Log prediction confidence scores for anomaly detection

## 🔧 Security Updates

### 📦 Dependency Updates
- Dependencies are regularly updated and security vulnerabilities are addressed
- Use `pip audit` or `safety` to check for known vulnerabilities:

```bash
# Check for known security vulnerabilities
pip install safety
safety check

# Alternative with pip-audit
pip install pip-audit
pip-audit
```

### 🚀 Patch Release Process
1. Security fixes are prioritized and expedited
2. Patches are released as soon as they're validated
3. Security advisories are published for critical vulnerabilities
4. Users are notified through GitHub releases and security advisories

## 🏢 Production Deployment Security

### 🔐 Recommended Security Measures

#### Network Security
- Deploy behind a reverse proxy (nginx, traefik)
- Use HTTPS/TLS certificates
- Implement Web Application Firewall (WAF)
- Network segmentation and firewall rules

#### Access Control
- Implement proper authentication and authorization
- Use role-based access control (RBAC)
- Regular credential rotation
- Multi-factor authentication for admin access

#### Monitoring & Alerting
- Centralized logging with security information and event management (SIEM)
- Real-time security monitoring
- Automated alerting for security events
- Regular security audits and penetration testing

### 📋 Security Checklist for Production

- [ ] HTTPS/TLS enabled
- [ ] Authentication implemented
- [ ] Rate limiting configured
- [ ] Security headers set (HSTS, CSP, X-Frame-Options)
- [ ] Container security scanning implemented
- [ ] Regular security audits performed
- [ ] Incident response plan documented
- [ ] Backup and disaster recovery tested

## 🤝 Security Best Practices for Contributors

### 📝 Code Review Security Checklist
- [ ] Input validation implemented
- [ ] Authentication/authorization checked
- [ ] Sensitive data not logged
- [ ] SQL injection prevention
- [ ] XSS prevention in web interfaces
- [ ] CSRF protection implemented
- [ ] Secure dependency versions used

### 🧪 Security Testing
- Run security tests as part of CI/CD pipeline
- Use tools like:
  - `bandit` for Python security linting
  - `owasp-zap` for API security testing
  - `trivy` for container vulnerability scanning

```bash
# Security linting
pip install bandit
bandit -r src/

# Container scanning
docker run --rm -v /var/run/docker.sock:/var/run/docker.sock \
  aquasecurity/trivy image fiap-ml-eng-tc4:latest
```

## 📞 Contact

For security-related questions or concerns:
- **GitHub Issues**: [Create a private security issue](https://github.com/YOUR_USERNAME/fiap_5mlt_tc4/issues)
- **Response Time**: Within 48 hours for security reports

## 🙏 Acknowledgments

We appreciate the security research community for their responsible disclosure practices and contributions to keeping open source software secure.

---

*This security policy is inspired by industry best practices and the [OpenSSF Security Guide](https://bestpractices.coreinfrastructure.org/en). Last updated: January 2025*
