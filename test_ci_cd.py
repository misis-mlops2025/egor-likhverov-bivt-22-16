#!/usr/bin/env python3
"""
Test script to validate CI/CD pipeline setup locally.

This script tests various components of the CI/CD pipeline before
committing to ensure everything works correctly.
"""

from pathlib import Path
import subprocess
import sys


class CICDTester:
    """Test class for CI/CD pipeline validation."""

    def __init__(self):
        self.project_root = Path(__file__).parent
        self.tests_passed = 0
        self.tests_failed = 0
        self.test_results = []

    def log_test(self, test_name: str, passed: bool, message: str = ""):
        """Log test result."""
        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"{status}: {test_name}")
        if message:
            print(f"    {message}")

        if passed:
            self.tests_passed += 1
        else:
            self.tests_failed += 1

        self.test_results.append({"name": test_name, "passed": passed, "message": message})

    def run_command(self, command: list, cwd: Path | None = None) -> tuple:
        """Run a command and return (success, output)."""
        try:
            work_dir = cwd or self.project_root
            result = subprocess.run(
                command,
                cwd=work_dir,
                capture_output=True,
                text=True,
                timeout=300,  # 5 minute timeout
            )
            return result.returncode == 0, result.stdout + result.stderr
        except subprocess.TimeoutExpired:
            return False, "Command timed out"
        except Exception as e:
            return False, str(e)

    def test_python_syntax(self):
        """Test Python syntax in all Python files."""
        print("\n🔍 Testing Python syntax...")

        python_files = list(self.project_root.rglob("*.py"))
        syntax_errors = []

        for py_file in python_files:
            # Skip virtual environment and cache directories
            if any(skip in str(py_file) for skip in [".venv", "__pycache__", ".pytest_cache"]):
                continue

            success, output = self.run_command([sys.executable, "-m", "py_compile", str(py_file)])

            if not success:
                syntax_errors.append(f"{py_file}: {output}")

        if syntax_errors:
            self.log_test(
                "Python Syntax Check", False, f"Syntax errors in {len(syntax_errors)} files"
            )
            for error in syntax_errors[:3]:  # Show first 3 errors
                print(f"    {error}")
        else:
            self.log_test("Python Syntax Check", True, f"Checked {len(python_files)} files")

    def test_code_formatting(self):
        """Test code formatting with black."""
        print("\n🎨 Testing code formatting...")

        success, output = self.run_command(["uv", "run", "black", "--check", "--diff", "."])
        self.log_test(
            "Black Formatting Check",
            success,
            "Code is properly formatted" if success else "Code formatting issues found",
        )

    def test_import_sorting(self):
        """Test import sorting with isort."""
        print("\n📦 Testing import sorting...")

        success, output = self.run_command(["uv", "run", "isort", "--check-only", "--diff", "."])
        self.log_test(
            "Import Sorting Check",
            success,
            "Imports are properly sorted" if success else "Import sorting issues found",
        )

    def test_linting(self):
        """Test linting with flake8."""
        print("\n🔍 Testing linting...")

        # Exclude .venv directory and other common directories
        success, output = self.run_command(
            [
                "uv",
                "run",
                "flake8",
                "--exclude=.venv,__pycache__,.git,.pytest_cache,dist,build",
                "--count",
                "--quiet",
                ".",
            ]
        )
        self.log_test(
            "Flake8 Linting",
            success,
            "No linting issues found" if success else "Linting issues detected",
        )

    def test_unit_tests(self):
        """Run unit tests."""
        print("\n🧪 Running unit tests...")

        success, output = self.run_command(["uv", "run", "pytest", "tests/", "-v", "--tb=short"])
        self.log_test(
            "Unit Tests", success, "All tests passed" if success else "Some tests failed"
        )

    def test_dvc_pipeline(self):
        """Test DVC pipeline."""
        print("\n🔄 Testing DVC pipeline...")

        # Check if DVC is initialized
        if not (self.project_root / ".dvc").exists():
            self.log_test("DVC Pipeline", False, "DVC not initialized")
            return

        success, output = self.run_command(["uv", "run", "dvc", "status"])
        self.log_test(
            "DVC Status Check",
            success,
            "DVC pipeline is up to date" if success else "DVC pipeline needs updates",
        )

    def test_docker_build(self):
        """Test Docker build."""
        print("\n🐳 Testing Docker build...")

        # Check if Docker is available
        docker_success, _ = self.run_command(["docker", "--version"])
        if not docker_success:
            self.log_test("Docker Build", False, "Docker not available")
            return

        # Check if we can access Docker daemon
        docker_access_success, _ = self.run_command(["docker", "info"])
        if not docker_access_success:
            self.log_test("Docker Build", False, "Docker daemon not accessible (permission issue)")
            return

        # Test build
        success, output = self.run_command(
            ["docker", "build", "--target", "testing", "-t", "test-build", "."]
        )
        self.log_test(
            "Docker Build Test",
            success,
            "Docker image built successfully" if success else "Docker build failed",
        )

        # Clean up test image
        if success:
            self.run_command(["docker", "rmi", "test-build"])

    def test_package_build(self):
        """Test package building."""
        print("\n📦 Testing package build...")

        success, output = self.run_command(["uv", "build"])
        self.log_test(
            "Package Build",
            success,
            "Package built successfully" if success else "Package build failed",
        )

    def test_mlflow_config(self):
        """Test MLFlow configuration."""
        print("\n🔄 Testing MLFlow configuration...")

        # Test if MLFlow config file exists and is syntactically correct
        mlflow_config = self.project_root / "mlflow" / "mlflow_config.py"
        if not mlflow_config.exists():
            self.log_test("MLFlow Config", False, "MLFlow config file not found")
            return

        success, output = self.run_command(
            [sys.executable, "-m", "py_compile", str(mlflow_config)]
        )
        self.log_test(
            "MLFlow Config Syntax",
            success,
            "MLFlow config syntax is valid" if success else "MLFlow config has syntax errors",
        )

    def test_github_workflows(self):
        """Test GitHub Actions workflow syntax."""
        print("\n🔧 Testing GitHub workflows...")

        workflows_dir = self.project_root / ".github" / "workflows"
        if not workflows_dir.exists():
            self.log_test("GitHub Workflows", False, "Workflows directory not found")
            return

        workflow_files = list(workflows_dir.glob("*.yml"))
        syntax_errors = []

        for workflow_file in workflow_files:
            # Basic YAML syntax check
            try:
                import yaml

                with open(workflow_file, "r") as f:
                    yaml.safe_load(f)
            except ImportError:
                # If yaml is not available, skip detailed validation
                continue
            except Exception as e:
                syntax_errors.append(f"{workflow_file.name}: {e}")

        if syntax_errors:
            self.log_test(
                "GitHub Workflow Syntax",
                False,
                f"Syntax errors in {len(syntax_errors)} workflow files",
            )
        else:
            self.log_test(
                "GitHub Workflow Syntax", True, f"Checked {len(workflow_files)} workflow files"
            )

    def test_project_structure(self):
        """Test project structure requirements."""
        print("\n📁 Testing project structure...")

        required_files = [
            "pyproject.toml",
            "Dockerfile",
            "README.md",
            ".github/workflows/ci.yml",
            ".github/workflows/publish.yml",
            ".github/workflows/docker.yml",
        ]

        missing_files = []
        for file_path in required_files:
            full_path = self.project_root / file_path
            if not full_path.exists():
                missing_files.append(file_path)

        if missing_files:
            self.log_test("Project Structure", False, f"Missing files: {', '.join(missing_files)}")
        else:
            self.log_test("Project Structure", True, "All required files present")

    def run_all_tests(self):
        """Run all tests."""
        print("🚀 Starting CI/CD Pipeline Validation Tests")
        print("=" * 50)

        # Run all test methods
        test_methods = [
            self.test_project_structure,
            self.test_python_syntax,
            self.test_code_formatting,
            self.test_import_sorting,
            self.test_linting,
            self.test_unit_tests,
            self.test_dvc_pipeline,
            self.test_docker_build,
            self.test_package_build,
            self.test_mlflow_config,
            self.test_github_workflows,
        ]

        for test_method in test_methods:
            try:
                test_method()
            except Exception as e:
                self.log_test(test_method.__name__, False, f"Test failed with exception: {e}")

        # Print summary
        self.print_summary()

    def print_summary(self):
        """Print test summary."""
        print("\n" + "=" * 50)
        print("📊 TEST SUMMARY")
        print("=" * 50)

        total_tests = self.tests_passed + self.tests_failed
        pass_rate = (self.tests_passed / total_tests * 100) if total_tests > 0 else 0

        print(f"Total Tests: {total_tests}")
        print(f"Passed: {self.tests_passed} ✅")
        print(f"Failed: {self.tests_failed} ❌")
        print(f"Pass Rate: {pass_rate:.1f}%")

        if self.tests_failed > 0:
            print("\n❌ FAILED TESTS:")
            for result in self.test_results:
                if not result["passed"]:
                    print(f"  - {result['name']}: {result['message']}")

        print("\n" + "=" * 50)

        if self.tests_failed == 0:
            print("🎉 All tests passed! Your CI/CD pipeline is ready.")
            return True
        else:
            print("⚠️  Some tests failed. Please fix the issues before committing.")
            return False


def main():
    """Main function."""
    tester = CICDTester()
    success = tester.run_all_tests()
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
