import os
import subprocess
import sys


def test_cli_handles_generated_text_on_legacy_windows_encoding():
    environment = os.environ.copy()
    environment["PYTHONIOENCODING"] = "cp1252"
    result = subprocess.run(
        [sys.executable, "-m", "mini_gpt_torch", "--mode", "byte", "--steps", "1", "--device", "cpu"],
        capture_output=True,
        encoding="cp1252",
        env=environment,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "Generated:" in result.stdout
