"""The workflow's package lookup (.github/pin.sh) stops the install step, naming the package, instead of skipping it."""
import os
import subprocess

import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def install_step(cwd, package):
    """Runs the lookup as the workflow does: an assignment under bash -e, then a stand-in for pip install."""
    script = f'x=$(bash "{REPO_ROOT}/.github/pin.sh" {package})\necho "install $x"'
    return subprocess.run(["bash", "-e", "-c", script], cwd=cwd, capture_output=True, text=True)


@pytest.mark.parametrize("package", ["torch", "torchvision", "huggingface-hub"])
def test_the_workflow_finds_its_pins(package):
    r = install_step(REPO_ROOT, package)
    assert r.returncode == 0 and r.stdout.startswith(f"install {package}==") and r.stdout.count("\n") == 1


@pytest.mark.parametrize("text", ["torchvision==0.29.2\n", "torch>=2.15.0\n", "torch==2.15.0\ntorch==2.16.0\n", ""])
def test_a_missing_loose_or_double_pin_stops_the_install(tmp_path, text):
    (tmp_path / "requirements.txt").write_text(text)
    r = install_step(tmp_path, "torch")
    assert r.returncode == 1 and "one line 'torch==<version>'" in r.stderr and r.stdout == ""
