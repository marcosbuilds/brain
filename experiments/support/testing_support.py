"""Helpers for tests that depend on optional local infrastructure."""
import shutil
import subprocess


def docker_daemon_available(timeout_seconds: float = 5.0) -> bool:
    """Check both the Docker CLI and its local daemon without starting either."""
    if shutil.which("docker") is None:
        return False
    try:
        result = subprocess.run(
            ["docker", "info", "--format", "{{.ServerVersion}}"],
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return result.returncode == 0
