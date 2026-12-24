"""What brings production back after a reboot: /health, docker_watch.sh and docker_start.sh's checks. The scripts run
against stand-ins for docker, systemctl and curl that log their calls."""

import os
import subprocess

import pytest

import main

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

FAKES = {
    "docker": """
echo "docker $*" >> "$LOG"
case "$*" in
  info) [ -e "$TMP/docker_up" ] ;;
  *RestartPolicy*) [ -n "$POLICY" ] && echo "$POLICY" ;;
  *Mounts*) echo "$STORE" ;;
  *State*) echo "$STATE" ;;
  start*) exit "${START_EXIT:-0}" ;;
esac""",
    "systemctl": """
echo "systemctl $*" >> "$LOG"
case "$*" in *"start docker"*) [ -n "$DOCKER_BROKEN" ] || touch "$TMP/docker_up" ;; esac""",
    "curl": 'printf %s "$HTTP"',
    "timeout": 'shift; exec "$@"',
    "loginctl": 'echo "$LINGER"',
}


@pytest.fixture
def run(tmp_path):
    bin_dir, store = tmp_path / "bin", tmp_path / "store"
    bin_dir.mkdir()
    store.mkdir()
    (store / "chicago-il").mkdir()
    (tmp_path / "docker_up").touch()
    for name, body in FAKES.items():
        (bin_dir / name).write_text("#!/bin/bash" + ("\n" + body.lstrip("\n")) + "\n")
        (bin_dir / name).chmod(0o755)

    def run(script="docker_watch.sh", **env):
        env = {"POLICY": "unless-stopped", "STATE": "running", "HTTP": "200", "STORE": str(store), "LINGER": "yes",
               "XDG_RUNTIME_DIR": str(tmp_path), "HOME": str(tmp_path), "SIDEWALK_AI_API_KEY": "k", **env,
               "TMP": str(tmp_path), "LOG": str(tmp_path / "log"), "PATH": f"{bin_dir}:{os.environ['PATH']}"}
        r = subprocess.run(["bash", script], env=env, capture_output=True, text=True, cwd=ROOT)
        log = tmp_path / "log"
        calls = log.read_text().splitlines() if log.exists() else []
        acted = [c for c in calls if c.split()[1] in ("start", "restart", "stop", "rm", "run") or "start docker" in c]
        return r, acted
    run.tmp = tmp_path
    return run


@pytest.mark.parametrize("http", ["200", "000", "401", "502"])
def test_watch_is_silent_and_leaves_a_running_container_alone(run, http):
    r, acted = run(HTTP=http)   # 000: loading or busy; 401: a version without /health
    assert (r.returncode, r.stdout, acted) == (0, "", [])


@pytest.mark.parametrize("state", ["exited", "created"])
def test_watch_starts_a_container_that_is_down(run, state):
    assert run(STATE=state)[1] == ["docker start sidewalk-ai-api"]


def test_watch_reports_a_failed_start(run):
    r, _ = run(STATE="exited", START_EXIT="1")
    assert r.returncode == 1 and "did not start" in r.stdout


def test_watch_restarts_a_container_that_cannot_see_the_store(run):
    assert run(HTTP="503")[1] == ["docker restart -t 30 sidewalk-ai-api"]


def test_watch_respects_a_deliberate_stop(run):
    r, acted = run(STATE="exited", POLICY="no")
    assert (r.returncode, r.stdout, acted) == (0, "", [])


@pytest.mark.parametrize("state, http", [("exited", "000"), ("running", "503")])
def test_watch_waits_for_the_store(run, state, http):
    empty = run.tmp / "empty"
    empty.mkdir()
    for store in (empty, run.tmp / "missing"):
        r, acted = run(STATE=state, HTTP=http, STORE=str(store))
        assert r.returncode == 1 and "empty, missing" in r.stdout and acted == []


def test_watch_starts_docker_first(run):
    (run.tmp / "docker_up").unlink()
    assert run(STATE="exited")[1] == ["systemctl --user start docker.service", "docker start sidewalk-ai-api"]


def test_watch_says_what_it_cannot_fix(run):
    (run.tmp / "docker_up").unlink()
    assert "Docker did not start" in run(DOCKER_BROKEN="1")[0].stdout
    assert "enable-linger" in run(XDG_RUNTIME_DIR=str(run.tmp / "none"))[0].stdout
    (run.tmp / "docker_up").touch()
    assert "docker_start.sh" in run(POLICY="")[0].stdout


def start_script(run, store):
    """docker_start.sh with the panorama folder replaced by `store`."""
    text = open(os.path.join(ROOT, "docker_start.sh")).read()
    line = next(x for x in text.splitlines() if x.startswith("PANOS_DIR="))
    script = run.tmp / "start.sh"
    script.write_text(text.replace(line, f"PANOS_DIR={store}"))
    return str(script)


def test_start_refuses_without_the_store_and_leaves_the_old_container(run):
    r, acted = run(start_script(run, run.tmp / "missing"))
    assert r.returncode == 1 and "Is it mounted?" in r.stderr and acted == []


def test_start_warns_when_a_reboot_would_end_it(run):
    script = start_script(run, run.tmp / "store")
    r, acted = run(script)
    assert r.returncode == 0 and r.stderr == "" and any(c.startswith("docker run") for c in acted)
    assert "will not survive a reboot" in run(script, LINGER="no")[0].stderr


def test_health(tmp_path, monkeypatch):
    client = main.create_app(main.Models(None, {}, {})).test_client()
    for scrapes, status in ((None, 200), (str(tmp_path), 503), (str(tmp_path / "missing"), 503)):
        monkeypatch.setattr(main, "SCRAPES_DIR", scrapes)
        r = client.get("/health")   # no key
        assert r.status_code == status and r.get_json()["api_version"] == main.API_VERSION
    (tmp_path / "chicago-il").mkdir()
    monkeypatch.setattr(main, "SCRAPES_DIR", str(tmp_path))
    assert client.get("/health").status_code == 200
    assert client.get("/process").status_code == 401
