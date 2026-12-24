#!/bin/bash
# Brings production back when it is down and nobody asked for that. Run it from cron (see README.md, "After a reboot"):
#
#   */5 * * * * /m-make2/make2/sidewalk-ai-api/docker_watch.sh 2>&1 | logger -t sidewalk-ai-api-watch
#
# `--restart unless-stopped` covers a crash, but not a reboot where something wasn't ready yet: Docker tries each
# container once when it starts, and doesn't try again if the GPU driver or the panorama folder was missing.
# It prints only when something is wrong or it acts. To keep production down on purpose, first run
# `docker update --restart=no sidewalk-ai-api`; this script then leaves it alone.
NAME=sidewalk-ai-api
URL=http://127.0.0.1:60654/health

export XDG_RUNTIME_DIR=${XDG_RUNTIME_DIR:-/run/user/$(id -u)}  # cron doesn't set it, and systemctl --user needs it
export DOCKER_HOST=${DOCKER_HOST:-unix://$XDG_RUNTIME_DIR/docker.sock}
stop_with() { echo "$*"; exit 1; }

[ -d "$XDG_RUNTIME_DIR" ] || stop_with "$XDG_RUNTIME_DIR is missing, so Docker can't run: lingering is off for this" \
  "account. Ask CSE IT for 'loginctl enable-linger $(id -un)', or log in and run this again."

if ! timeout 60 docker info >/dev/null 2>&1; then
  echo "Docker is not answering; starting it."
  # daemon-reload: the unit file is in the home folder, which may have been mounted after systemd looked for it.
  # reset-failed: systemd stops trying after a few quick failures.
  systemctl --user daemon-reload
  systemctl --user reset-failed docker.service 2>/dev/null
  systemctl --user start docker.service && timeout 60 docker info >/dev/null 2>&1 ||
    stop_with "Docker did not start: see 'journalctl --user -u docker'."
fi

policy=$(docker inspect -f '{{.HostConfig.RestartPolicy.Name}}' $NAME 2>/dev/null) ||
  stop_with "There is no container named $NAME: run ./docker_start.sh."
[ "$policy" = unless-stopped ] || exit 0  # kept down on purpose

# Never run without the panoramas: a panorama that Google no longer has would be reported as gone for good.
store=$(docker inspect -f '{{range .Mounts}}{{.Source}}{{end}}' $NAME)
[ -n "$(timeout 20 ls "$store" 2>/dev/null | head -n 1)" ] ||
  stop_with "The panorama folder $store is empty, missing or not answering; not starting anything."

state=$(docker inspect -f '{{.State.Status}}' $NAME)
case "$state" in
  exited|created)
    echo "$NAME is $state; starting it."
    docker start $NAME >/dev/null || stop_with "$NAME did not start; trying again next time." ;;
  running)
    # Only its own 503 leads to a restart. No answer means it is loading its models or busy with a request.
    status=$(curl -s -o /dev/null -w '%{http_code}' --max-time 30 $URL)
    if [ "$status" = 503 ]; then
      echo "$NAME can't see the panorama folder, which is there now; restarting it."
      docker restart -t 30 $NAME >/dev/null || stop_with "$NAME did not restart; trying again next time."
    fi ;;
  *)
    echo "$NAME is $state." ;;
esac
