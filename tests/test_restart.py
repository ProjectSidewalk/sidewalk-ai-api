"""What brings production back after a reboot: /health, docker_watch.sh and docker_start.sh's checks. The scripts run
in the bare environment cron gives them, against stand-ins for docker, systemctl, curl and others that log their calls."""

import fcntl
import os
import shlex
import shutil
import subprocess
import sys

import pytest

import main

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
START = "docker start sidewalk-ai-api"
RESTART = "docker restart -t 30 sidewalk-ai-api"

# Each stand-in first reads the test's settings from a file, because the scripts themselves run without them.
# docker inspect, curl, flock and loginctl fail on any other arguments than the ones the real commands need.
# `timeout` sets TIMED, so that a command that could hang and was called without it is logged as "untimed".
FAKES = {
    "docker": """
echo "docker $*" >> "$LOG"
[ -n "$TIMED" ] || echo "untimed docker $*" >> "$LOG"
case "$*" in
  info) [ "$DOCKER_HOST" = "unix://$RUN/docker.sock" ] && [ -e "$TMP/docker_up" ] ;;
  "container inspect -f {{.HostConfig.RestartPolicy.Name}} sidewalk-ai-api") [ -n "$POLICY" ] && echo "$POLICY" ;;
  "container inspect -f {{range .Config.Env}}{{println .}}{{end}} sidewalk-ai-api")
    printf '%s\\n' PATH=/bin SIDEWALK_AI_API_KEY=k "$STORE_VAR=$STORE" OLD_SIDEWALK_SCRAPES_DIR=/x ;;
  "container inspect -f {{.State.Status}} sidewalk-ai-api") [ -n "$STATE" ] && echo "$STATE" ;;
  *inspect*) echo "unexpected: docker $*" >&2; exit 1 ;;
  start*) exit "${START_EXIT:-0}" ;;
  restart*) exit "${RESTART_EXIT:-0}" ;;
  run*) exit "${RUN_EXIT:-0}" ;;
esac""",
    "systemctl": """
echo "systemctl $*" >> "$LOG"
[ -n "$TIMED" ] || echo "untimed systemctl $*" >> "$LOG"
[ "$XDG_RUNTIME_DIR" = "$RUN" ] && [ -z "$BUS_DOWN" ] || { echo "Failed to connect to bus" >&2; exit 1; }
case "$*" in *"start docker"*) [ -n "$DOCKER_LATE$DOCKER_BROKEN" ] || touch "$TMP/docker_up" ;; esac""",
    "sleep": 'echo "sleep $*" >> "$TMP/waits"\n[ -z "$DOCKER_LATE" ] || touch "$TMP/docker_up"',
    "curl": """
case "$*" in *"--max-time 30 "*) ;; *) echo "untimed curl $*" >> "$LOG" ;; esac
for option in "-s" "-o /dev/null" "-w %{http_code}"; do
  case " $* " in *" $option "*) ;; *) echo "curl was not given $option" >&2; exit 2 ;; esac
done
case "$*" in *" http://127.0.0.1:60654/health") printf %s "$HTTP" ;; *) printf 000 ;; esac""",
    "ls": '[ -n "$TIMED" ] || echo "untimed ls $*" >> "$LOG"\nexec /bin/ls "$@"',
    "timeout": 'echo "timeout $*" >> "$TMP/waits"\nshift; TIMED=1 exec "$@"',
    "flock": '[ "$*" = "-n 9" ] || exit 1\n'
             f'exec {shlex.quote(sys.executable)} -ISc "import fcntl; fcntl.flock(9, fcntl.LOCK_EX | fcntl.LOCK_NB)"'
             ' 2>/dev/null',
    "loginctl": '[ "$*" = "show-user $(id -un) -p Linger --value" ] || exit 1\necho "$LINGER"; [ -n "$LINGER" ]',
    "crontab": '[ "$*" = -l ] && [ -n "$CRONTAB" ] || { echo "no crontab for you" >&2; exit 1; }\necho "$CRONTAB"',
}
CRON_LINE = "*/5 * * * * /m-make2/make2/sidewalk-ai-api/docker_watch.sh 2>&1 | logger -t sidewalk-ai-api-watch"


@pytest.fixture
def run(tmp_path):
    bin_dir, store, runtime = tmp_path / "bin", tmp_path / "store", tmp_path / "run" / str(os.getuid())
    bin_dir.mkdir()
    runtime.mkdir(parents=True)
    (store / "chicago-il").mkdir(parents=True)
    (tmp_path / "docker_up").touch()
    for name, body in FAKES.items():
        (bin_dir / name).write_text(f"#!/bin/bash\n. {shlex.quote(str(tmp_path / 'settings'))}\n{body.lstrip()}\n")
        (bin_dir / name).chmod(0o755)

    def run(script="docker_watch.sh", *args, path=f"{bin_dir}:/usr/bin:/bin", store=store, **settings):
        """Runs a script, with this test's folders in place of the real ones. Returns the result and what it did."""
        settings = {"POLICY": "unless-stopped", "STATE": "running", "HTTP": "200", "STORE": store, "LINGER": "yes",
                    "CRONTAB": f"# m h dom mon dow command\n{CRON_LINE}\n0 4 * * * /bin/true",
                    "STORE_VAR": "SIDEWALK_SCRAPES_DIR", **settings, "RUN": runtime, "TMP": tmp_path,
                    "LOG": tmp_path / "log"}
        (tmp_path / "settings").write_text("".join(f"{k}={shlex.quote(str(v))}\n" for k, v in settings.items()))
        (tmp_path / "log").write_text("")
        (tmp_path / "waits").write_text("")
        text = open(os.path.join(ROOT, script)).read()
        old, new = {"docker_watch.sh": ("/run/user/", f"{tmp_path}/run/"),
                    "docker_start.sh": ("/m-makeabilitylab/makeabilitylab/sidewalk_panos/Panoramas", str(store))}[script]
        assert old in text
        (tmp_path / script).write_text(text.replace(old, shlex.quote(new)))
        shutil.copymode(os.path.join(ROOT, script), tmp_path / script)
        env = {"HOME": str(tmp_path), "PATH": path}
        if script == "docker_start.sh":
            env["SIDEWALK_AI_API_KEY"] = "k"
        # Run directly, as cron and the README do, so a script must be executable and name its shell.
        r = subprocess.run([str(tmp_path / script), *args], env=env, capture_output=True, text=True)
        run.calls = (tmp_path / "log").read_text().splitlines()
        run.waits = (tmp_path / "waits").read_text().splitlines()   # each time limit and sleep, in order
        if script == "docker_watch.sh":
            assert [c for c in run.calls if c.startswith("untimed")] == []
        return r, [c for c in run.calls if c.split()[1] in ("start", "restart", "stop", "rm", "run")
                   or "start docker" in c]
    run.tmp, run.bin, run.runtime = tmp_path, bin_dir, runtime
    return run


@pytest.mark.parametrize("script", ["docker_watch.sh", "docker_start.sh"])
def test_scripts_name_bash(script):
    """They use {1..12} and `source`, which plain sh may not have. Where sh is bash, the other tests can't tell."""
    with open(os.path.join(ROOT, script)) as f:
        assert f.readline() == "#!/bin/bash\n"


@pytest.mark.parametrize("http", ["200", "000", "401", "502"])
def test_watch_is_silent_and_leaves_a_running_container_alone(run, http):
    r, acted = run(HTTP=http)   # 000: loading or busy; 401: a version without /health
    assert (r.returncode, r.stdout, acted) == (0, "", [])


@pytest.mark.parametrize("state", ["exited", "created"])
def test_watch_starts_a_container_that_is_down(run, state):
    r, acted = run(STATE=state)
    assert acted == [START] and f"is {state}; starting it" in r.stdout


def test_watch_leaves_a_container_that_docker_is_restarting(run):
    r, acted = run(STATE="restarting", HTTP="503")
    assert r.returncode == 0 and "is restarting" in r.stdout and acted == []


def test_watch_reports_a_failed_start(run):
    r, _ = run(STATE="exited", START_EXIT="1")
    assert r.returncode == 1 and "did not start" in r.stdout


def test_watch_restarts_a_container_that_cannot_see_the_store(run):
    r, acted = run(HTTP="503")
    assert acted == [RESTART] and "restarting it" in r.stdout


def test_watch_restarts_at_most_once_an_hour(run):
    assert run(HTTP="503")[1] == [RESTART]
    r, acted = run(HTTP="503")
    assert r.returncode == 1 and "less than an hour ago" in r.stdout and acted == []
    assert run(STATE="exited")[1] == [START]   # a container that is down is still started
    stamp = run.runtime / "sidewalk-ai-api-watch.restarted"
    now = stamp.stat().st_mtime
    for age, expected in ((3400, []), (3700, [RESTART]), (-7200, [RESTART])):   # the last: the clock was set back
        os.utime(stamp, (now - age,) * 2)
        assert run(HTTP="503")[1] == expected


def test_watch_tries_a_failed_restart_again_next_time(run):
    for _ in range(2):
        r, acted = run(HTTP="503", RESTART_EXIT="124")
        assert r.returncode == 1 and "did not restart; trying again" in r.stdout and acted == [RESTART]
    assert run(HTTP="503")[1] == [RESTART]


def test_watch_does_nothing_when_it_cannot_write_its_files(run):
    stamp, lock = (run.runtime / f"sidewalk-ai-api-watch.{x}" for x in ("restarted", "lock"))
    stamp.symlink_to(run.tmp / "missing" / "file")
    os.utime(stamp, (0, 0), follow_symlinks=False)
    r, acted = run(HTTP="503")
    assert r.returncode == 1 and "Can't write" in r.stdout and acted == []
    lock.unlink()
    lock.mkdir()
    r, _ = run(STATE="exited")
    assert r.returncode == 1 and "Can't write" in r.stdout and "still going" not in r.stdout and run.calls == []


def test_watch_respects_a_deliberate_stop(run):
    for state, http in (("exited", "000"), ("running", "503")):
        r, acted = run(STATE=state, HTTP=http, POLICY="no")
        assert (r.returncode, r.stdout, acted) == (0, "", [])
    (run.tmp / "docker_up").unlink()   # also when Docker itself has to be started
    assert run(STATE="exited", POLICY="no")[1] == ["systemctl --user start docker.service"]


def test_watch_leaves_it_to_a_run_that_is_still_going(run):
    with open(run.runtime / "sidewalk-ai-api-watch.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        r, acted = run(STATE="exited")
        assert "still going" in r.stdout and acted == [] and run.calls == []
    assert run(STATE="exited")[1] == [START]


@pytest.mark.parametrize("state, http", [("exited", "000"), ("running", "503")])
def test_watch_waits_for_the_store(run, state, http):
    empty = run.tmp / "empty"
    empty.mkdir()
    (run.tmp / "file").touch()
    (run.tmp / "dangling").symlink_to(run.tmp / "missing")
    for store in (empty, run.tmp / "missing", run.tmp / "file", run.tmp / "dangling"):
        r, acted = run(STATE=state, HTTP=http, store=store)
        assert r.returncode == 1 and f"{store} is empty, missing" in r.stdout and acted == []
    r, acted = run(STATE=state, HTTP=http, STORE_VAR="OTHER")
    assert r.returncode == 1 and "SIDEWALK_SCRAPES_DIR" in r.stdout and acted == []


@pytest.mark.parametrize("late", ["", "1"])   # late: systemctl returns before Docker answers
def test_watch_starts_docker_first(run, late):
    (run.tmp / "docker_up").unlink()
    r, acted = run(STATE="exited", DOCKER_LATE=late)
    assert "Docker is not answering" in r.stdout and acted == ["systemctl --user start docker.service", START]
    assert [c for c in run.calls if c.startswith("systemctl")] == [
        "systemctl --user daemon-reload", "systemctl --user reset-failed docker.service",
        "systemctl --user start docker.service"]
    assert run.waits.count("sleep 5") == (1 if late else 0)   # no longer than Docker needs


def test_watch_limits_every_wait(run):
    (run.tmp / "docker_up").unlink()
    run(DOCKER_BROKEN="1")
    check = "timeout 20 docker info"
    assert run.waits == [check, "timeout 30 systemctl --user daemon-reload",
                         "timeout 30 systemctl --user reset-failed docker.service",
                         "timeout 90 systemctl --user start docker.service"] + [check, "sleep 5"] * 12 + [check]
    (run.tmp / "docker_up").touch()
    for settings, last in (({"STATE": "exited"}, START), ({"HTTP": "503"}, RESTART)):
        run(**settings)
        assert [w.split(" -f ")[0] for w in run.waits] == [
            check, *["timeout 30 docker container inspect"] * 2, f"timeout 20 ls {run.tmp}/store/",
            "timeout 30 docker container inspect", f"timeout 120 {last}"]


def test_watch_says_what_it_cannot_fix(run):
    assert "docker_start.sh" in run(POLICY="")[0].stdout
    r, acted = run(STATE="")
    assert r.returncode == 1 and "Can't read the state" in r.stdout and acted == []
    (run.tmp / "docker_up").unlink()
    assert "Docker did not start" in run(DOCKER_BROKEN="1")[0].stdout
    r, acted = run(BUS_DOWN="1")
    assert "systemctl --user" in r.stdout and "bus" in r.stderr and "did not start" not in r.stdout and acted == []
    (run.runtime / "sidewalk-ai-api-watch.lock").unlink()
    run.runtime.rmdir()
    assert "enable-linger" in run()[0].stdout


@pytest.mark.parametrize("command", ["docker", "systemctl", "curl", "flock", "timeout"])
def test_watch_names_a_command_that_cron_cannot_find(run, command):
    (run.bin / command).unlink()
    r, _ = run(path=str(run.bin))
    assert r.returncode == 1 and f"{command} is not on PATH" in r.stdout and run.calls == []


def test_start_refuses_without_the_store_and_leaves_the_old_container(run):
    (run.tmp / "empty").mkdir()   # what an unmounted folder looks like
    (run.tmp / "file").touch()
    for store in (run.tmp / "empty", run.tmp / "missing", run.tmp / "file"):
        r, acted = run("docker_start.sh", store=store)
        assert r.returncode == 1 and "Is it mounted?" in r.stderr and acted == []
    assert "Usage" in run("docker_start.sh", "prod", store=run.tmp / "missing")[0].stderr


def test_start_runs_the_container_the_watch_script_expects(run):
    _, acted = run("docker_start.sh")
    # The old container goes first: a second one can't have its name.
    assert acted[:2] == ["docker stop -t 30 sidewalk-ai-api", "docker rm -f sidewalk-ai-api"] and len(acted) == 3
    store = run.tmp / "store"
    for option in ("--restart unless-stopped", "--name sidewalk-ai-api", "-p 127.0.0.1:60654:5000",
                   f"-e SIDEWALK_SCRAPES_DIR={store}", f"-v {store}:{store}:ro",
                   "--log-opt max-size=50m --log-opt max-file=5"):
        assert f" {option} " in acted[-1]
    _, acted = run("docker_start.sh", "dev")
    assert " --name sidewalk-ai-api-dev " in acted[-1] and "--restart" not in acted[-1]


def test_start_warns_when_a_reboot_would_end_it(run):
    r, acted = run("docker_start.sh")
    assert r.returncode == 0 and r.stderr == "" and any(c.startswith("docker run") for c in acted)
    assert "lingering is off" in run("docker_start.sh", LINGER="no")[0].stderr
    assert "Could not tell" in run("docker_start.sh", LINGER="")[0].stderr
    assert run("docker_start.sh", "dev", LINGER="no", CRONTAB="")[0].stderr == ""   # dev isn't meant to survive one


@pytest.mark.parametrize("crontab", ["", f"#{CRON_LINE}", f" \t# {CRON_LINE}", "0 4 * * * /bin/true",
                                     "0 4 * * * /x/backup.sh", None])
def test_start_warns_when_the_watch_has_no_cron_line(run, crontab):
    settings = {"CRONTAB": crontab or ""}
    if crontab is None:   # no crontab command at all: a PATH with only the stand-ins and what the script needs
        (run.bin / "crontab").unlink()
        for command in ("id", "head", "grep"):
            (run.bin / command).symlink_to(shutil.which(command))
        settings["path"] = str(run.bin)
    r, acted = run("docker_start.sh", **settings)
    assert r.returncode == 0 and acted[-1].startswith("docker run")   # it only warns
    assert r.stderr.startswith("WARNING: No cron line for docker_watch.sh") and r.stderr.count("\n") == 1


def test_start_accepts_the_cron_line_the_watch_script_gives(run):
    with open(os.path.join(ROOT, "docker_watch.sh")) as f:
        assert f"#   {CRON_LINE}\n" in f
    for line in (CRON_LINE, f"  {CRON_LINE}"):
        r, _ = run("docker_start.sh", CRONTAB=line)
        assert (r.returncode, r.stdout, r.stderr) == (0, "", "")


def test_start_fails_when_docker_run_does(run):
    r, _ = run("docker_start.sh", RUN_EXIT="1", LINGER="no", CRONTAB="")
    assert r.returncode == 1 and r.stderr == ""


def test_health(tmp_path, monkeypatch):
    client = main.create_app(main.Models(None, {}, {})).test_client()
    ok, missing = (200, "ok"), (503, "pano store missing")
    for scrapes, expected in ((None, ok), (str(tmp_path), missing), (str(tmp_path / "missing"), missing)):
        monkeypatch.setattr(main, "SCRAPES_DIR", scrapes)
        r = client.get("/health")   # no key
        assert (r.status_code, r.get_json()["status"]) == expected
        assert r.get_json()["api_version"] == main.API_VERSION
    (tmp_path / "chicago-il").mkdir()
    monkeypatch.setattr(main, "SCRAPES_DIR", str(tmp_path))
    assert client.get("/health").status_code == 200
    assert client.post("/process").status_code == 401
