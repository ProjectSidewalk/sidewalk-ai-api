#!/bin/bash
# Brings production back when it is down and nobody asked for that. Run it from cron (see README.md, "After a reboot"),
# with the path of your production clone, once `curl http://127.0.0.1:60654/health` answers "ok":
#
#   */5 * * * * /m-make2/make2/sidewalk-ai-api/docker_watch.sh 2>&1 | logger -t sidewalk-ai-api-watch
#
# `--restart unless-stopped` covers a crash, but not a reboot where something wasn't ready yet: Docker tries each
# container once when it starts, and doesn't try again if the GPU driver or the panorama folder was missing.
# It prints only when something is wrong or it acts. To keep production down on purpose, first run
# `docker update --restart=no sidewalk-ai-api`; this script then leaves it alone.
NAME=sidewalk-ai-api
URL=http://127.0.0.1:60654/health

stop_with() { echo "$*"; exit 1; }
docker_answers() { timeout 20 docker info >/dev/null 2>&1; }
inspect() { timeout 30 docker container inspect -f "$1" $NAME; }

for command in docker systemctl curl flock timeout; do
  command -v $command >/dev/null || stop_with "$command is not on PATH ($PATH), so this can't work." \
    "Add a line PATH=... with its folder at the top of the crontab."
done

export XDG_RUNTIME_DIR=${XDG_RUNTIME_DIR:-/run/user/$(id -u)}  # cron doesn't set it, and systemctl --user needs it
export DOCKER_HOST=${DOCKER_HOST:-unix://$XDG_RUNTIME_DIR/docker.sock}
[ -d "$XDG_RUNTIME_DIR" ] || stop_with "$XDG_RUNTIME_DIR is missing, so Docker can't run: lingering is off for this" \
  "account. Ask CSE IT for 'loginctl enable-linger $(id -un)', or log in and run this again."

# One run at a time. The lock goes when this script ends, however it ends.
exec 9>"$XDG_RUNTIME_DIR/$NAME-watch.lock" || stop_with "Can't write to $XDG_RUNTIME_DIR; not doing anything."
flock -n 9 || stop_with "The previous run is still going; leaving it to that one."

if ! docker_answers; then
  echo "Docker is not answering; starting it."
  # daemon-reload: the unit file is in the home folder, which may have been mounted after systemd looked for it.
  # reset-failed: systemd stops trying after a few quick failures.
  timeout 30 systemctl --user daemon-reload ||
    stop_with "'systemctl --user' does not work here (its error is above), so Docker can't be started."
  timeout 30 systemctl --user reset-failed docker.service 2>/dev/null
  timeout 90 systemctl --user start docker.service
  for _ in {1..12}; do docker_answers && break; sleep 5; done  # it may need a moment after "start" returns
  docker_answers || stop_with "Docker did not start: see 'journalctl --user -u docker'."
fi

policy=$(inspect '{{.HostConfig.RestartPolicy.Name}}') ||
  stop_with "Can't read the container $NAME (error above). If there is none, run ./docker_start.sh."
[ "$policy" = unless-stopped ] || exit 0  # kept down on purpose

# Never run without the panoramas: a panorama that Google no longer has would be reported as gone for good.
# docker_start.sh mounts the folder at the same path in the container, and passes that path in this variable.
store=$(inspect '{{range .Config.Env}}{{println .}}{{end}}' | sed -n 's/^SIDEWALK_SCRAPES_DIR=//p')
[ -n "$store" ] || stop_with "Can't read SIDEWALK_SCRAPES_DIR from the container $NAME; not doing anything."
[ -n "$(timeout 20 ls "$store/" 2>/dev/null | head -n 1)" ] ||
  stop_with "The panorama folder $store is empty, missing or not answering; not starting anything."

state=$(inspect '{{.State.Status}}') || stop_with "Can't read the state of $NAME; not doing anything."
case "$state" in
  exited|created)
    echo "$NAME is $state; starting it."
    timeout 120 docker start $NAME >/dev/null || stop_with "$NAME did not start; trying again next time." ;;
  running)
    # Only its own 503 leads to a restart. No answer means it is loading its models or busy with a request.
    [ "$(curl -s -o /dev/null -w '%{http_code}' --max-time 30 $URL)" = 503 ] || exit 0
    # A restart that doesn't help would otherwise be repeated on every run, each costing a minute or two of loading.
    # "! -newermt now" ignores a time in the future, left by a clock that was set back.
    restarted=$XDG_RUNTIME_DIR/$NAME-watch.restarted
    [ -z "$(find "$restarted" -mmin -60 ! -newermt now 2>/dev/null)" ] ||
      stop_with "$NAME can't see the panorama folder, though it was restarted less than an hour ago; leaving it." \
        "Can the container list that folder?"
    touch "$restarted" || stop_with "Can't write to $XDG_RUNTIME_DIR; not restarting $NAME."
    echo "$NAME can't see the panorama folder, which is there now; restarting it."
    timeout 120 docker restart -t 30 $NAME >/dev/null ||
      { rm -f "$restarted"; stop_with "$NAME did not restart; trying again next time."; } ;;
  *)
    echo "$NAME is $state." ;;
esac
