# GitHub Secrets Configuration

This document outlines the required GitHub secrets for the CI/CD pipeline to work properly.

## Required Secrets

### 1. PyPI Publishing
- `PYPI_API_TOKEN`: Your PyPI API token for publishing to the main PyPI repository
- `TEST_PYPI_API_TOKEN`: Your Test PyPI API token for publishing to test repository

### 2. Docker Hub
- `DOCKER_USERNAME`: Your Docker Hub username
- `DOCKER_PASSWORD`: Your Docker Hub password or access token

### 3. AWS/MLFlow (Optional)
- `AWS_ACCESS_KEY_ID`: AWS access key for MLFlow S3 storage
- `AWS_SECRET_ACCESS_KEY`: AWS secret key for MLFlow S3 storage

### 4. Slack Notifications (Optional)
- `SLACK_WEBHOOK_URL`: Slack webhook URL for notifications

### 5. Codecov (Optional)
- `CODECOV_TOKEN`: Codecov token for coverage reporting

## How to Set Up Secrets

1. Go to your GitHub repository
2. Navigate to `Settings` > `Secrets and variables` > `Actions`
3. Click `New repository secret`
4. Add each secret from the list above

## PyPI Setup

1. Create an account on [PyPI](https://pypi.org/)
2. Create an account on [Test PyPI](https://test.pypi.org/)
3. Generate API tokens:
   - For PyPI: Go to Account Settings > API tokens > Add API token
   - For Test PyPI: Same process on test.pypi.org
4. Add the tokens as repository secrets

## Docker Hub Setup

1. Create a Docker Hub account if you don't have one
2. Create an access token:
   - Go to Account Settings > Security > New Access Token
   - Give it a descriptive name (e.g., "github-actions")
   - Copy the generated token
3. Add your username and token as repository secrets

## AWS Setup (for MLFlow)

1. Create an AWS account if you don't have one
2. Create an IAM user with programmatic access
3. Attach policies for S3 access to the MLFlow bucket
4. Note down the access key ID and secret access key
5. Add them as repository secrets

## Environment Protection Rules

The workflows use environment protection rules for additional safety:

### `release` Environment
- Required reviewers: You can specify who must approve releases
- Wait timer: Optional waiting period before deployment
- Deployment branch policy: Restrict which branches can deploy

### `staging` Environment
- Similar protection rules for staging deployments

## Security Best Practices

1. **Never commit secrets to your repository**
2. **Use the principle of least privilege** - give only necessary permissions
3. **Rotate secrets regularly** - update your API tokens and passwords
4. **Monitor access** - check who has access to your secrets
5. **Use separate tokens** for different environments (test vs production)

## Testing the Setup

After configuring secrets:

1. Create a test pull request to trigger the CI workflow
2. Check that all tests pass and security scans run
3. Merge to main branch to test the publishing workflow
4. Create a tag to test the Docker build workflow

## Troubleshooting

### Common Issues

1. **Permission Denied**: Check that the token has correct permissions
2. **Invalid Credentials**: Verify the secret names and values
3. **Rate Limiting**: Check API quotas for PyPI/Docker Hub
4. **Network Issues**: Check firewall rules for external services

### Debugging

1. Check the Actions tab in GitHub for detailed logs
2. Look for specific error messages in workflow runs
3. Test secrets locally before adding to GitHub
4. Use GitHub's secret scanning to detect accidental commits

## Additional Resources

- [GitHub Actions Security](https://docs.github.com/en/actions/security-guides)
- [PyPI API Tokens](https://packaging.python.org/guides/publishing-package-distribution-releases-using-github-actions-ci-cd-workflows/)
- [Docker Hub Access Tokens](https://docs.docker.com/docker-hub/access-tokens/)
- [AWS IAM Best Practices](https://docs.aws.amazon.com/IAM/latest/UserGuide/best-practices.html)
