
# sidewalk-ai-api

  

This serves as an API implementation of the Project Sidewalk AI models for tagging ([crosswalk](https://huggingface.co/projectsidewalk/sidewalk-tagger-ai-crosswalk), [curb ramp](https://huggingface.co/projectsidewalk/sidewalk-tagger-ai-curbramp), [obstacle](https://huggingface.co/projectsidewalk/sidewalk-tagger-ai-obstacle), [surface problem](https://huggingface.co/projectsidewalk/sidewalk-tagger-ai-surfaceproblem)) and [validating](https://huggingface.co/collections/projectsidewalk/project-sidewalk-validator-models-6797bd158d5e385e464dbe45) labels.

**This README contains the basic steps for setting up the API, but for a detailed usage guide on using the API, please see [API_USAGE.md](https://github.com/ProjectSidewalk/sidewalk-ai-api/blob/main/docs/API_USAGE.md)**  

## Requirements

- Docker

- NVIDIA GPU drivers, version 580 or newer (the image uses CUDA 13.2), on a Turing or newer GPU

	- If you aren't sure whether you have these, check if the `nvidia-smi` command works

- NVIDIA Container Toolkit for Docker

	- https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html

	- Don't forget [this step!!](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html#configuring-docker)

- A good amount of disk space - the docker image is quite large
- Lots of VRAM (9-10 GB MINIMUM)

### After cloning, don't forget to download the submodules
```bash
git submodule init
git submodule update
```

## Get the models

The models are served from `models/` in this checkout (about 8 GB, not in git). Each one is a folder, `models/<name>/<revision>/`, with a `SHA256SUMS` listing its files. `sidewalk_ai_api/model_map.py` pins the hash of every list, so a missing or changed file stops the build, and stops the API at startup.

`fetch_models.py` fills the folder. It needs only Python 3.9 or newer. Copy the models from your own storage, a folder with the same layout:

```bash
export SIDEWALK_MODEL_STORE=/path/to/store
python3 fetch_models.py
```

Or download the published ones from HuggingFace. This happens only when you ask for it, and nothing contacts HuggingFace after that:

```bash
python3 fetch_models.py --from-huggingface
```

Use one or the other: with `SIDEWALK_MODEL_STORE` set, `--from-huggingface` is refused.

To start a store, copy a filled `models/` folder to storage that is backed up. Never edit a model's folder in place; you can make the store read-only.

**Disk space:** besides the image, each clone you build in keeps its own `models/` (about 8 GB), and Docker makes a temporary copy of it during a build. `models/` and everything in it must be real files, not links, because Docker copies a link as a link. After a model changes, `fetch_models.py` names old versions you can delete.

### Add or change a model

1. Put its files in a new folder. A validator needs `config.json`, `preprocessor_config.json`, `model.safetensors` and `confidence_precision_map.json` (the same file as `accuracy_mappings/<label_type>.json`); a tagger needs its `.pth`.
2. Run `python3 fetch_models.py --manifest <folder>`. It writes `SHA256SUMS` and prints its hash.
3. Rename the folder to `<store>/<name>/<revision>/`. For a model that is only in our storage, the revision is that hash. For one on HuggingFace, it is the commit.
4. In `model_map.py`, set the entry's `revision`, `manifest_sha256` and `training_date`. For a validator, also set `accuracy_map_sha256`, replace `accuracy_mappings/<label_type>.json`, and update its entry in `accuracy_mappings/provenance.json`.
5. For a model on HuggingFace, record its files' hashes in `tests/hub_model_files.json`, and a validator's map in `tests/hub_accuracy_maps.json`. The tests check those records against `model_map.py`, and `python3 regression/check_hub_maps.py` checks `model_map.py` and the maps against HuggingFace.

To go back to an older model, revert that change to `model_map.py` and `accuracy_mappings/` and rebuild, or start an older image (below).

## Build

```bash

./docker_build.sh

```

This needs `python3` 3.9 or newer on the machine. It runs `fetch_models.py`, copies the models into the image, and ends by loading every model on the CPU, with the GPUs hidden. That took 2.5 GB of memory at its peak on a Mac, where most weights stay on disk until used; it has not been measured on Linux, so allow 8 GB. If any step fails, the build stops and the image you had is still the one `./docker_start.sh` uses.

## Run

Every request needs a password, set as `SIDEWALK_AI_API_KEY` on both this server and the Sidewalk website. Make it long and random (`openssl rand -hex 32`): nothing slows down guessing, so its length is the protection. Keep it in a file only you can read, which `docker_start.sh` loads on its own:

```bash

echo  'export SIDEWALK_AI_API_KEY=<your-key>'  >  ~/.sidewalk-ai-api.env
chmod  600  ~/.sidewalk-ai-api.env
./docker_start.sh

```

Or, to run the container by hand, export it first (rather than typing it into the `docker run` line, so it stays out of your shell history). Keep the `127.0.0.1:` in front of the port: without it Docker opens the port to every machine that can reach this one, with no https. Keep the log options too: every request writes a log line, and without a cap the log grows until the disk is full.

```bash

export  SIDEWALK_AI_API_KEY=<your-key>
docker  run  --gpus  all  --runtime  nvidia  -d  -p  127.0.0.1:5000:5000  --log-opt  max-size=50m  --log-opt  max-file=5  -e  SIDEWALK_AI_API_KEY  sidewalk-ai-api

```

To test changes next to the production instance, build and start with `dev`. This runs a separate `sidewalk-ai-api-dev` container on `127.0.0.1:60655` (it needs its own ~9–10 GB of VRAM). To reach it from your own machine, tunnel in with `ssh -L 60655:127.0.0.1:60655 <server>` and send requests to `http://localhost:60655/process`. Remove it with `docker rm -f sidewalk-ai-api-dev` when you're done. To check that your changes didn't change the models' outputs, run `python3 regression/compare.py` on the server while both are running; it compares prod and dev on a fixed set of labels. If prod is older than API 1.2.8 and dev is not, add `--expect-tags-off`: 1.2.8 stopped suggesting tag removals and "grass", and without the flag nearly every label fails. With any other pair of versions the flag itself fails.

```bash

./docker_build.sh  dev
./docker_start.sh  dev

```

To redeploy prod, pull and run `./docker_build.sh && ./docker_start.sh` (about a minute or two of downtime while the models load; see [How production is deployed](#how-production-is-deployed) for the full procedure and the first-time setup). Each build is also tagged with its version, build time, and commit, e.g. `sidewalk-ai-api:1.0.1-2026-10-14-1803-5a9487c`. To roll back to an older build:

```bash

docker images sidewalk-ai-api                              # list builds, newest first
docker tag sidewalk-ai-api:<older-tag> sidewalk-ai-api
./docker_start.sh

```

Each build contains its own copy of every model, so rolling back also rolls back the models, even if the store has changed since. Old builds take several GB each; delete ones you don't need with `docker rmi sidewalk-ai-api:<tag>`.

## How production is deployed

Last checked against the server 2026-10-26. Nothing here is secret; the key never goes in this repo.

- **Where it runs.** The lab's GPU server. Its Apache serves HTTPS for `sidewalk-ai-api.cs.washington.edu` and
  forwards every request to `127.0.0.1:60654`, the port `./docker_start.sh` publishes. There is **no deploy
  webhook, deploy job or cron** (GitHub Actions only runs the tests and a trial image build): merging to `main`
  deploys nothing until someone runs the steps below on the server.
- **Docker is rootless and per account.** There is no system Docker daemon; each account runs its own, so
  `docker ps` shows only your containers and **production belongs to whichever account started it**. Only that
  account (or root) can stop it. It should survive a reboot: see "After a reboot" below.
  The NVIDIA runtime is already set up for rootless use, so `--gpus all` works without root.
- **First-time setup** (once per account).
  1. Ask CSE IT (`support@cs.washington.edu`) for subordinate uid/gid ranges in `/etc/subuid` and `/etc/subgid`.
     Rootless Docker won't start without them; they are the usual reason `dockerd-rootless-setuptool.sh install`
     fails.
  2. Keep Docker's storage off your NFS home, whose quota the multi-GB images would fill: make
     `/m-make2/make2/<username>_docker` and write `~/.config/docker/daemon.json`:
     ```json
     {
         "data-root": "/m-make2/make2/<username>_docker",
         "runtimes": {
             "nvidia": {
                 "path": "/usr/bin/nvidia-container-runtime",
                 "runtimeArgs": []
             }
         }
     }
     ```
  3. Run `dockerd-rootless-setuptool.sh install`. If it says to set `DOCKER_HOST`, put that in your shell rc, or every
     `docker` command says "Cannot connect to the Docker daemon". Then `systemctl --user start docker.service`;
     `docker ps` without an error means the daemon is up. `docker info | grep 'Storage Driver'` should say
     `overlay2`, not `vfs`, which stores a full copy of every layer.
  4. `loginctl enable-linger`, so the daemon and container survive logout and reboot. It needs CSE IT here
     (`sudo loginctl enable-linger <username>`).
  5. Clone this repo with `git clone --recursive` onto the local pool, e.g. `/m-make2/make2/sidewalk-ai-api/`, and
     fill its models folder ([Get the models](#get-the-models)). Keep a second clone (e.g.
     `/m-make2/make2/sidewalk-ai-api-dev/`) for testing branches, so the production clone stays on `main`. Each clone
     has its own models folder, about 8 GB.
  6. Put the API key in `~/.sidewalk-ai-api.env` (`chmod 600`). It is the website stages' `SIDEWALK_AI_API_KEY`, so
     to change it, change both at the same time. Get it from the current deployer in person, never by chat or ticket.
  7. Run `./docker_build.sh && ./docker_start.sh`, wait for the models to load, and check that
     `curl http://127.0.0.1:60654/health` says `"status": "ok"`. Only then `crontab -e` and add the line from
     the top of `docker_watch.sh`, with your clone's path (until then, `./docker_start.sh` warns that it is missing).
     If `/health` says `pano store missing` while the folder is there, the container can't list the folder: fix that
     first, or the watch will restart production once an hour.
- **After a reboot.** Docker tries to start the container once, when its daemon starts, and doesn't try again if the
  GPU driver or the panorama folder wasn't there yet. `docker_watch.sh`, run every 5 minutes by cron, starts Docker and
  the container when they are down, waits while the panorama folder is missing, and restarts a container that
  can't see that folder, at most once an hour (so if the folder drops out twice within an hour, the second restart
  waits). It can't help if lingering is off (step 4), and says so. Its messages:
  `journalctl -t sidewalk-ai-api-watch`. To check from anywhere:
  `curl https://sidewalk-ai-api.cs.washington.edu/health`. **To keep production down on purpose**, run
  `docker update --restart=no sidewalk-ai-api` before `docker stop`; `./docker_start.sh` undoes that. With any restart
  setting but `unless-stopped`, the watch leaves the container alone and says nothing, even when it is down.
  While the panorama folder is missing, `./docker_start.sh` refuses too, on purpose: the API stays down until it is back.
- **After a system update**, check that `crontab -l` still has the `docker_watch.sh` line and that
  `loginctl show-user $(id -un) -p Linger` says `yes`. If the cron line is gone, the watch no longer runs and nothing is
  logged; only `./docker_start.sh` warns about it, at the next deploy.
- **Handing production to another account.** The old account first removes its cron line, then its container
  (`docker rm -f sidewalk-ai-api`). Otherwise its watch keeps starting the old container and competes for the port.
- **Testing a branch first.** In the dev clone, `./docker_build.sh dev && ./docker_start.sh dev` runs a second
  instance beside production (another ~9-10 GB of VRAM; check `nvidia-smi`). `python3 regression/compare.py` then
  sends a fixed set of labels to both and reports every output that changed (its docstring explains the results). To
  deploy API 1.2.8 over an older version, run it with `--expect-tags-off`, which allows only that release's change.
  Remove it with `docker rm -f sidewalk-ai-api-dev`.
- **The first time with models in `models/` (API 1.2.7), on dev, before touching production:**
  1. `python3 --version` must say 3.9 or newer. `./docker_build.sh` checks this too, before it builds anything.
  2. Check the disk space ([Get the models](#get-the-models)) and fill `models/`.
  3. Build dev, watching memory during the last build step (`free -h`): if the server runs short, the kernel may stop
     the build, or something else. Then start dev, and run `regression/compare.py --expect-tags-off` (while production
     is older than 1.2.8) and `regression/parity_smoke.py`.
  4. Time a start with a cold disk cache, as after a reboot: every start now reads and checks all 8 GB before loading.
     Restart dev when the files have dropped out of memory (or ask CSE IT to drop the cache), and time it until
     `curl http://127.0.0.1:60655/health` answers. That is production's downtime at each deploy, crash or reboot; if
     it is more than a minute or two, correct the figure under both [Run](#run) and "Deploying".
- **Deploying.** In the production clone, on `main`: `git fetch`, then `git log --oneline HEAD..origin/main` to check
  the incoming commits are ones you expect (the build runs whatever you check out), then `git pull`. To deploy a tag
  instead: `git fetch --tags`, `git log --oneline HEAD..<tag>`, `git checkout <tag>` (one from before
  `docker_watch.sh` existed also turns the watch off). Either way, then
  `./docker_build.sh && ./docker_start.sh`. If the new commits pin a model that `models/` doesn't have, the build stops
  and says so, and production keeps running: fill the folder ([Get the models](#get-the-models)) and build again.
  Expect a minute or two of 502s while the models are checked and loaded. Check
  `docker logs -f sidewalk-ai-api`. Every response, and every `label_ai_assessment` row on the website, carries
  `api_version` and the model revisions, so the database shows what is live.
- **Going back.** Follow "To roll back to an older build" under [Run](#run): tag the old image and run
  `./docker_start.sh`. **Don't run `./docker_build.sh`**, which would point the tag at a new build again. Don't check out
  and build a version before 1.2.7 either: that code knows nothing of `models/` and would copy all 8 GB of it into the
  image. If you must build one, move `models/` out of the clone first.
- **Logs.** `docker logs sidewalk-ai-api` has one line per answered request, rejected ones included: the caller's
  address, the time, the request, the status, the response size and the time taken. The address is the
  `X-Forwarded-For` header (`-` for a request that didn't come through Apache). Apache adds the real address at the
  end, so **trust only the last address on the line**: any before it were sent by the caller and can be made up. A
  request killed at the 120 s timeout gets no line, only gunicorn's `WORKER TIMEOUT`. A failed inference also leaves
  its traceback. `docker_start.sh` caps the log at 5 files of 50 MB.
- **Handing production to another account.** Only one daemon can hold port 60654. The new owner does setup steps 1-6
  and runs `./docker_build.sh`; the current owner runs
  `docker update --restart=no sidewalk-ai-api && docker stop -t 30 sidewalk-ai-api`; the new owner then runs
  `./docker_start.sh` right away. Downtime is the model load, not the build.

## Try an example

```bash

curl -X POST -H "Authorization: Bearer $SIDEWALK_AI_API_KEY" -F "label_type=curbramp" -F "panorama_id=rZufe3aXwB2Syor0lKAqqw" -F "x=0.77746582031" -F "y=0.58459472656" http://127.0.0.1:5000/process

```
Please note that x and y are normalized coordinates (between 0 and 1) on the equirectangular image.
The sample response below is from API 1.0.4 and the 2025-08 validators (since API 1.2.8 `tags_not_present` is always empty); the version, revisions and dates in a current response come from `sidewalk_ai_api/model_map.py`.
>  ```{"api_version":"1.0.4","image_source":"cache","label_type":"curbramp","tag_scores":{"debris / pooled water":1.6009700232189061e-07,"missing tactile warning":0.9999617338180542,"narrow":9.827788744587451e-06,"not enough landing space":1.6410160696977982e-06,"not level with street":5.565861016521012e-08,"points into traffic":1.844670691752981e-06,"steep":4.775402430823306e-06,"surface problem":4.025090305503909e-08},"tagger_model_id":"validated-dino-cls-b-curbramp-tags-best","tagger_revision":"cbd3a9632fc594a6f62de850757ae199761d0c4a","tagger_training_date":"12-03-2024","tags":["missing tactile warning"],"tags_not_present":["points into traffic","surface problem"],"validation_estimated_accuracy":0.9598393574297188,"validation_result":"correct","validation_score":0.999808132648468,"validator_model_id":"sidewalk-validator-ai-curbramp","validator_revision":"969ad5a33079db7885c9e9a4eb5cd0f39d8fe57a","validator_training_date":"08-16-2025"} ```

Please note that `tag_scores` and `tags` will not be returned if the `label_type` does not match the following:
`["crosswalk", "curbramp", "obstacle", "surfaceproblem"]`

Likewise, `validation_result`, `validation_score`, `validation_map_score`, and `validation_estimated_accuracy` will not be returned if the `label_type` does not match the following:
`["crosswalk", "curbramp", "obstacle", "surfaceproblem", "nocurbramp"]`

This is because we do not have models for other label types yet.

**For a more detailed guide on using the API, please see [API_USAGE.md](https://github.com/ProjectSidewalk/sidewalk-ai-api/blob/main/docs/API_USAGE.md)**
