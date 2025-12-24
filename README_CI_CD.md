# CI/CD Pipeline Documentation

This document describes the complete CI/CD pipeline setup for the ML homework project.

## Overview

The project implements a comprehensive CI/CD pipeline with three main components:

1. **Continuous Integration (CI)** - Automated testing, linting, and security scanning
2. **Continuous Deployment (CD)** - Automated library publishing to PyPI
3. **Docker Pipeline** - Automated Docker image building and pushing to Docker Hub

## Pipeline Architecture

```
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│   Push/PR       │    │   Merge to Main  │    │   Tag Release   │
└─────────┬───────┘    └─────────┬────────┘    └─────────┬───────┘
          │                      │                       │
          ▼                      ▼                       ▼
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│   CI Workflow   │    │  Publish Workflow│    │ Docker Workflow │
│                 │    │                  │    │                 │
│ • Linting       │    │ • Build Package  │    │ • Build Image   │
│ • Testing       │    │ • Test Package   │    │ • Security Scan │
│ • Security Scan │    │ • Publish PyPI   │    │ • Push to Hub   │
│ • Coverage      │    │ • Create Release │    │ • Multi-platform│
└─────────────────┘    └──────────────────┘    └─────────────────┘
```

## Workflows

### 1. CI Workflow (`.github/workflows/ci.yml`)

**Triggers:**
- Push to `main`, `master`, or `develop` branches
- Pull requests to `main` or `master`

**Jobs:**

#### lint-and-test
- **Python versions:** 3.10, 3.11
- **Steps:**
  - Code formatting check (black)
  - Import sorting check (isort)
  - Linting (flake8)
  - Type checking (mypy)
  - Unit tests (pytest)
  - Coverage reporting
  - DVC pipeline testing
  - ML pipeline testing

#### security-scan
- **Tools:** Trivy vulnerability scanner
- **Output:** SARIF format uploaded to GitHub Security tab

#### dependency-check
- **Purpose:** Check for outdated dependencies
- **Tool:** `uv pip list --outdated`

### 2. Publish Workflow (`.github/workflows/publish.yml`)

**Triggers:**
- Push to `main`/`master` (auto-version and publish to Test PyPI)
- Release creation (publish to PyPI)
- PR merge (build and test)

**Jobs:**

#### build-and-test
- Runs on PR merge
- Builds package
- Runs package validation

#### publish-to-pypi
- **Environment:** `release` (with protection rules)
- **Features:**
  - Automatic version bumping
  - Tag creation
  - Publishing to Test PyPI (on push)
  - Publishing to PyPI (on release)
  - GitHub release creation

#### notify-slack
- **Optional:** Slack notifications for release status

### 3. Docker Workflow (`.github/workflows/docker.yml`)

**Triggers:**
- Tag pushes (`v*`)
- Pull requests (affecting Docker files)
- Manual workflow dispatch

**Jobs:**

#### test-docker-build
- **Purpose:** Test Docker build on PR
- **Steps:** Build and test image functionality

#### build-and-push
- **Multi-platform:** linux/amd64, linux/arm64
- **Features:**
  - Security scanning (Trivy)
  - SBOM generation
  - Metadata extraction
  - Caching with GitHub Actions cache

#### multi-platform-build
- **Purpose:** Build platform-specific images
- **Architecture:** amd64, arm64

#### deploy-to-staging
- **Environment:** `staging`
- **Purpose:** Deploy to staging environment

## Docker Configuration

### Multi-stage Dockerfile

The `Dockerfile` includes multiple stages:

#### Base Stage
- Python 3.10-slim
- System dependencies
- uv package manager

#### Production Stage
- Non-root user (`mluser`)
- Health checks
- Optimized for production

#### Development Stage
- Development dependencies
- Testing tools

#### Specialized Stages
- **mlflow:** MLFlow server with AWS S3 integration
- **inference:** Model inference endpoint
- **airflow:** Apache Airflow with DAGs
- **jupyter:** Jupyter Lab for development

### Build Commands

```bash
# Production image
docker build --target production -t homework4:latest .

# MLFlow server
docker build --target mlflow -t homework4:mlflow .

# Development
docker build --target development -t homework4:dev .

# Jupyter Lab
docker build --target jupyter -t homework4:jupyter .
```

## MLFlow Integration

### Configuration
- **Tracking Server:** `http://89.169.171.107:8000`
- **S3 Storage:** Yandex Cloud (`https://storage.yandexcloud.net`)
- **Bucket:** `mlops-storage-misis`
- **Experiment Prefix:** `likhverov_egor`

### AWS Credentials
Configured via environment variables:
```bash
AWS_ACCESS_KEY_ID=YCAJE7EasWFd2LIH_j9tbt1Ar
AWS_SECRET_ACCESS_KEY=YCP5frOh73GPSCHB8_1OhKw7Nk259ak4wlLSFhoF
MLFLOW_S3_ENDPOINT_URL=https://storage.yandexcloud.net
```

### Usage
```python
from mlflow.mlflow_config import setup_mlflow_for_pipeline

# Setup MLFlow
config = setup_mlflow_for_pipeline()

# Log model
config.log_model(model, "random_forest")

# Log metrics
config.log_metrics({"accuracy": 0.85, "precision": 0.82})
```

## Project Configuration

### pyproject.toml Updates
- **Package metadata:** Authors, maintainers, license
- **Classifiers:** PyPI classifiers for better discoverability
- **Scripts:** Command-line entry points
- **URLs:** Project links (homepage, docs, repository)
- **Keywords:** ML, data science, MLOps terms

### Entry Points
```bash
homework4-train    # Run training pipeline
homework4-inference # Run inference
homework4-pipeline  # Run full pipeline
```

## Security Features

### 1. Secret Management
- GitHub repository secrets
- Environment protection rules
- Principle of least privilege

### 2. Security Scanning
- **Code scanning:** Trivy for vulnerabilities
- **Container scanning:** Docker image security
- **Dependency scanning:** Outdated package detection

### 3. Supply Chain Security
- SBOM generation
- Provenance tracking
- Vulnerability reporting

## Quality Assurance

### 1. Code Quality
- **Formatting:** Black (line length: 99)
- **Import sorting:** isort
- **Linting:** flake8
- **Type checking:** mypy

### 2. Testing
- **Unit tests:** pytest
- **Coverage:** Coverage reporting
- **Integration tests:** DVC pipeline testing
- **End-to-end tests:** ML pipeline testing

### 3. Performance
- **Caching:** GitHub Actions cache, Docker layer cache
- **Parallel execution:** Matrix builds for Python versions
- **Optimized builds:** Multi-stage Docker builds

## Monitoring and Observability

### 1. CI/CD Metrics
- Build success/failure rates
- Test coverage trends
- Performance benchmarks

### 2. MLFlow Tracking
- Experiment tracking
- Model registry
- Parameter and metric logging
- Artifact storage

### 3. Notifications
- Slack integration for releases
- GitHub status checks
- Email notifications (configurable)

## Deployment Strategies

### 1. Library Publishing
- **Test PyPI:** Automatic on every push to main
- **PyPI:** Manual on release creation
- **Version management:** Semantic versioning

### 2. Docker Deployment
- **Multi-platform:** AMD64 and ARM64 support
- **Tagging strategy:** Semantic version tags
- **Registry:** Docker Hub

### 3. Environment Promotion
- **Staging:** Automatic deployment on tag
- **Production:** Manual approval required
- **Rollback:** Tag-based rollback capability

## Troubleshooting

### Common Issues

1. **Build Failures**
   - Check dependency versions
   - Verify uv.lock consistency
   - Review Docker layer caching

2. **Test Failures**
   - Check test data availability
   - Verify DVC remote configuration
   - Review MLFlow connectivity

3. **Publishing Issues**
   - Verify PyPI tokens
   - Check package metadata
   - Review version conflicts

### Debugging Commands

```bash
# Local testing
uv sync --dev
uv run pytest tests/ -v
uv run black --check .
uv run flake8 .

# Docker testing
docker build --target testing -t test-build .
docker run --rm test-build

# MLFlow testing
python -m mlflow.mlflow_config
```

## Best Practices

### 1. Development
- Write tests for new features
- Update documentation
- Follow semantic versioning
- Use meaningful commit messages

### 2. Security
- Regularly update dependencies
- Review security scan results
- Rotate secrets regularly
- Use environment-specific configurations

### 3. Performance
- Optimize Docker layer caching
- Use appropriate base images
- Minimize image sizes
- Implement proper resource limits

## Future Enhancements

### Planned Features
1. **Advanced Testing:** Integration tests, performance tests
2. **Monitoring:** Prometheus metrics, Grafana dashboards
3. **Security:** Code signing, vulnerability management
4. **Automation:** Automated dependency updates, security patching

### Scalability Considerations
1. **Horizontal Scaling:** Kubernetes deployment
2. **Load Balancing:** Multiple instance support
3. **Data Pipeline:** Streaming data processing
4. **Model Serving:** Real-time inference endpoints

## Contributing

### Development Workflow
1. Fork the repository
2. Create feature branch
3. Make changes with tests
4. Submit pull request
5. Review and merge

### Code Review Process
- Automated checks must pass
- Manual review required
- Documentation updates
- Security considerations

This CI/CD pipeline provides a robust, secure, and automated workflow for ML model development, testing, and deployment.
