"""
Download the images for every species in the taxon CSV.

Two passes per species, in this order:
  - research-grade observations
  - captive/cultivated observations
Only observations whose licence is in `inaturalist.licenses` are used; every
photo of such an observation is downloaded, in the size `download.image_size`.
Files are saved as <data_dir>/<species>/<observation id>-<photo id>.<ext>.

Safe to interrupt (Ctrl-C, kill, crash) and re-run at any time:
  - files already on disk are skipped (by observation ID + photo ID);
  - each file is written to a temporary name and renamed when complete, so an
    interrupted download never leaves a truncated image behind;
  - .done_research / .done_captive marker files let a restart skip completed
    species+pass combinations without querying the API again. A marker is only
    written when every file of that pass was downloaded, or is permanently
    unavailable (HTTP 403/404/410, or not an image); permanently unavailable
    photos are listed in <logs_dir>/unavailable_photos_<K>of<N>.tsv.

Several machines can share the work with --shard K/N (species are divided
between the shards). The API and media limits apply per public IP address, so
only machines with different public IPs should run shards at the same time.

Each marker holds the UTC time at which its pass started. Two further modes use it:
  --update  fetch only what changed since the previous run: a species+pass that has a
            marker is queried with updated_since=<marker time minus
            download.update_margin_hours>; a species+pass without a marker (e.g. a species
            new in a refreshed taxon list) gets a full pass. An observation that is now
            identified as a different species is downloaded into its new folder, and its
            files in the old folder (and their resized PNGs) are moved to
            <superseded_dir>/<old folder>/ (listed in <logs_dir>/superseded_<K>of<N>.tsv).
            Observations already on disk are found through the manifest of the previous
            run (or, if there is none, by listing the data folder).
  --prune   run full passes for every species (markers ignored) and move the files of
            observations that iNaturalist no longer returns (deleted, re-identified,
            relicensed) to <pruned_dir>/<folder>/ (listed in <logs_dir>/pruned_<K>of<N>.tsv).
Markers written without a time count with the marker file's modification time.
"""

import argparse
import glob
import os
import shutil
import socket
import sys
import threading
import time
from collections import deque
from datetime import datetime, timedelta, timezone
from concurrent.futures import ThreadPoolExecutor, as_completed, TimeoutError as FutureTimeoutError

import pandas as pd
import requests
import yaml
from time import sleep
from retrying import retry
from requests.exceptions import RequestException
from os.path import exists
from tqdm import tqdm

# --- command line and configuration -----------------------------------
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--config", default="config.yaml")
ap.add_argument("--shard", default="0/1", help="K/N: process species K, K+N, K+2N, ... of the taxon list")
mode = ap.add_mutually_exclusive_group()
mode.add_argument("--update", action="store_true", help="fetch only observations changed since the previous run")
mode.add_argument("--prune", action="store_true",
                  help="full passes for all species; move files of observations no longer returned")
args = ap.parse_args()
with open(args.config) as f:
    cfg = yaml.safe_load(f)
dl = cfg["download"]

SHARD_K, SHARD_N = (int(x) for x in args.shard.split("/"))
if not 0 <= SHARD_K < SHARD_N:
    sys.exit(f"ERROR: --shard {args.shard}: K must be in 0..N-1")

NUM_WORKERS = int(dl["num_workers"])
REQUEST_TIMEOUT = (5, 30)
PER_PAGE = 200

data_path = os.path.join(cfg["work_dir"], dl["data_dir"])
species_data_src = os.path.join(cfg["work_dir"], cfg["taxa"]["dir"], cfg["taxa"]["csv"])
logs_dir = os.path.join(cfg["work_dir"], cfg["logs_dir"])
place_id = cfg["inaturalist"]["place_id"]
image_size = dl["image_size"]
LICENSE_CODES = "%2C".join(cfg["inaturalist"]["licenses"])
png_path = os.path.join(cfg["work_dir"], cfg["resize"]["dst_dir"])
manifest_path = os.path.join(cfg["work_dir"], cfg["manifest"])
superseded_path = os.path.join(cfg["work_dir"], dl["superseded_dir"])
pruned_path = os.path.join(cfg["work_dir"], dl["pruned_dir"])
UPDATE_MARGIN = timedelta(hours=float(dl["update_margin_hours"]))

# --- shared HTTP session with a connection pool sized to the worker count -
_session = requests.Session()
_adapter = requests.adapters.HTTPAdapter(pool_connections=NUM_WORKERS, pool_maxsize=NUM_WORKERS)
_session.mount("https://", _adapter)

# --- hard wall-clock timeout, independent of requests' own timeout tuple ---
# REQUEST_TIMEOUT bounds connect time and the gap between socket reads; it does
# not bound DNS resolution, and a pooled connection silently dropped by a
# NAT/proxy/firewall can block a worker thread indefinitely. The network call
# therefore runs in a side executor with a real deadline; if it fires, the
# stuck thread is abandoned and the call is treated as a transient failure
# (retried like any other). The side executor is larger than NUM_WORKERS so a
# few abandoned threads over a long run do not exhaust it.
HARD_REQUEST_TIMEOUT = 90  # seconds
_hard_timeout_executor = ThreadPoolExecutor(max_workers=NUM_WORKERS * 2,
                                             thread_name_prefix="hardtimeout")


def _run_with_hard_timeout(fn, *args, _hard_timeout=HARD_REQUEST_TIMEOUT, **kwargs):
    fut = _hard_timeout_executor.submit(fn, *args, **kwargs)
    try:
        return fut.result(timeout=_hard_timeout)
    except FutureTimeoutError:
        raise RequestException(f"hard timeout after {_hard_timeout}s (possible dead connection or DNS hang)")


# --- backoff configuration ----------------------------------------------
min_sleep = 0.2
max_sleep = 30.0
current_sleep = min_sleep
_sleep_lock = threading.Lock()

image_sizes = ["square", "thumb", "small", "medium", "large", "original"]


# --- proactive API rate limiter -----------------------------------------
# iNaturalist's API terms: max 100 requests/min hard throttle, with a request
# to stay at 60/min or lower (https://api.inaturalist.org/v1/docs/). This
# limiter paces every api.inaturalist.org call so that the limit is not hit.
# It only prevents short bursts; the rolling-window limiters below handle the
# daily/hourly volume limits.
class RateLimiter:
    def __init__(self, max_per_minute):
        self.min_interval = 60.0 / max_per_minute
        self._lock = threading.Lock()
        self._last_call = 0.0

    def wait(self):
        with self._lock:
            now = time.time()
            elapsed = now - self._last_call
            if elapsed < self.min_interval:
                sleep(self.min_interval - elapsed)
            self._last_call = time.time()


api_rate_limiter = RateLimiter(max_per_minute=dl["api_requests_per_minute"])


# --- rolling-window volume limiters --------------------------------------
# iNaturalist's guidance on sustained use:
#   - API (metadata): around 10,000 requests a day
#   - media downloads: at most 5 GB/hour and 24 GB/day
# The limits behave like a rolling window (a short pause only frees the
# oldest part of the window), so the limiters below are rolling windows too.
#
# RollingWindowLimiter paces by REQUEST COUNT (API metadata budget).
class RollingWindowLimiter:
    def __init__(self, budget, window_seconds):
        self.budget = budget
        self.window = window_seconds
        self._calls = deque()
        self._lock = threading.Lock()

    def wait(self):
        while True:
            with self._lock:
                now = time.time()
                while self._calls and now - self._calls[0] > self.window:
                    self._calls.popleft()
                if len(self._calls) < self.budget:
                    self._calls.append(now)
                    return
                sleep_for = self.window - (now - self._calls[0]) + 0.5
            sleep(max(0.5, sleep_for))


# RollingByteBudgetLimiter paces by BYTES TRANSFERRED (media budgets). A
# file's size isn't known until after it downloads, so wait() pre-books a
# running estimate and record() corrects the ledger with the real size. On a
# failed/retried download the estimate stays in the ledger (conservative).
class RollingByteBudgetLimiter:
    def __init__(self, budget_bytes, window_seconds, initial_estimate=800_000):
        self.budget = budget_bytes
        self.window = window_seconds
        self._entries = deque()  # each entry: [timestamp, bytes] (mutated in place by record())
        self._lock = threading.Lock()
        self._avg = initial_estimate

    def _prune(self, now):
        while self._entries and now - self._entries[0][0] > self.window:
            self._entries.popleft()

    def wait(self):
        while True:
            with self._lock:
                now = time.time()
                self._prune(now)
                used = sum(e[1] for e in self._entries)
                if used + self._avg <= self.budget:
                    entry = [now, self._avg]
                    self._entries.append(entry)
                    return entry
                sleep_for = self.window - (now - self._entries[0][0]) + 0.5
            sleep(max(0.5, sleep_for))

    def record(self, entry, actual_bytes):
        with self._lock:
            entry[1] = actual_bytes
            self._avg = 0.9 * self._avg + 0.1 * actual_bytes


# Budgets are per machine (per public IP address), slightly below the limits.
API_DAILY_WINDOW_SECONDS = 24 * 3600
MEDIA_HOURLY_BUDGET_BYTES = int(dl["media_gb_per_hour"] * 1024 ** 3)
MEDIA_HOURLY_WINDOW_SECONDS = 3600
MEDIA_DAILY_BUDGET_BYTES = int(dl["media_gb_per_day"] * 1024 ** 3)
MEDIA_DAILY_WINDOW_SECONDS = 24 * 3600

api_daily_limiter = RollingWindowLimiter(dl["api_requests_per_day"], API_DAILY_WINDOW_SECONDS)
media_hourly_limiter = RollingByteBudgetLimiter(MEDIA_HOURLY_BUDGET_BYTES, MEDIA_HOURLY_WINDOW_SECONDS)
media_daily_limiter = RollingByteBudgetLimiter(MEDIA_DAILY_BUDGET_BYTES, MEDIA_DAILY_WINDOW_SECONDS)


# --- species sharding ------------------------------------------------------
def shard_taxon_ids(taxon_ids):
    """Every machine sorts the same list the same way and keeps every N-th
    species starting at K."""
    ids = sorted(taxon_ids)
    return [tid for i, tid in enumerate(ids) if i % SHARD_N == SHARD_K]


def get_query(taxon_id, place_id=None, id_above=None, captive=False, updated_since=None):
    """Observations of one taxon whose licence is in LICENSE_CODES; paged by
    observation id (order_by=id, id_above), which has no result limit.
    updated_since: only observations created or changed since this UTC time."""
    parts = [
        "identified=true",
        "photos=true",
        f"license={LICENSE_CODES}",
        f"taxon_id={taxon_id}",
        f"per_page={PER_PAGE}",
        "order=asc",
        "order_by=id",
    ]
    if place_id is not None:
        parts.append(f"place_id={place_id}")
    if captive:
        parts.append("captive=true")
    else:
        parts.append("quality_grade=research")
    if updated_since is not None:
        parts.append("updated_since=" + updated_since.strftime("%Y-%m-%dT%H:%M:%SZ"))
    if id_above is not None:
        parts.append(f"id_above={id_above}")
    return "https://api.inaturalist.org/v1/observations?" + "&".join(parts)


@retry(stop_max_attempt_number=15, wait_exponential_multiplier=1000, wait_exponential_max=60000,
       retry_on_exception=lambda ex: isinstance(ex, RequestException))
def fetch_page(query, params):
    """Retry-wrapped page/metadata fetch. A 429 triggers the same shared backoff
    as image downloads; other non-200s and unparseable bodies are retried, with
    exponential backoff capped at 60 s between attempts, up to 15 attempts."""
    global current_sleep
    api_rate_limiter.wait()        # per-minute pacing
    api_daily_limiter.wait()       # rolling-24h volume pacing
    try:
        response = _run_with_hard_timeout(_session.get, query, params=params, timeout=REQUEST_TIMEOUT)
        if response.status_code == 429:
            print("Too many requests error! (page fetch)")
            with _sleep_lock:
                current_sleep = min(max_sleep, current_sleep * 2)
            raise RequestException("Too Many Requests (page fetch)")
        if response.status_code != 200:
            raise RequestException(f"HTTP Error {response.status_code} (page fetch)")
        return response.json()
    except RequestException:
        raise
    except ValueError:
        # response.json() raised JSONDecodeError (e.g. a 200 with an empty/truncated body)
        raise RequestException("Non-JSON response body (page fetch)")
    except Exception as e:
        raise RequestException(f"{type(e).__name__}: {e} (page fetch)")


# --- image type from the file's first bytes --------------------------------
def sniff_extension(head):
    if head.startswith(b"\xff\xd8\xff"):
        return "jpg"
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if head.startswith((b"GIF87a", b"GIF89a")):
        return "gif"
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "webp"
    return None


class PermanentlyUnavailable(RequestException):
    """The photo no longer exists upstream (HTTP 403/404/410) or is not an image."""
    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


PERMANENT_STATUS = {403, 404, 410}


@retry(stop_max_attempt_number=10, wait_fixed=2000,
       retry_on_exception=lambda ex: isinstance(ex, RequestException))
def download_image(url, tgt_stem, ext):
    """Download url to <tgt_stem>.<ext>. If ext is empty (URL without an
    extension), the extension is taken from the file's first bytes."""
    global current_sleep
    hourly_entry = media_hourly_limiter.wait()
    daily_entry = media_daily_limiter.wait()
    try:
        response = _run_with_hard_timeout(_session.get, url, timeout=REQUEST_TIMEOUT)
        if response.status_code == 200:
            with _sleep_lock:
                current_sleep = max(min_sleep, current_sleep * 0.5)
            content = response.content
            media_hourly_limiter.record(hourly_entry, len(content))
            media_daily_limiter.record(daily_entry, len(content))
            if not content:
                raise RequestException("empty response body")
            if not ext:
                ext = sniff_extension(content[:16])
                if ext is None:
                    raise PermanentlyUnavailable("not a recognised image")
            tgt_path = f"{tgt_stem}.{ext}"
            tmp_path = f"{tgt_path}.{os.getpid()}.tmp"
            with open(tmp_path, 'wb') as file:
                file.write(content)
            os.replace(tmp_path, tgt_path)
        else:
            if response.status_code == 429:
                print("Too many requests error!")
                with _sleep_lock:
                    current_sleep = min(max_sleep, current_sleep * 2)
                raise RequestException("Too Many Requests")
            elif response.status_code in PERMANENT_STATUS:
                raise PermanentlyUnavailable(f"HTTP {response.status_code}")
            else:
                raise RequestException(f"HTTP Error {response.status_code}")
    except RequestException:
        raise
    except Exception as e:
        raise RequestException(f"{type(e).__name__}: {e}")


class FailureCounter:
    """Thread-safe count of files that failed all their retries in one
    species+pass. _download_one() catches its own exceptions (so one bad file
    doesn't stop the page), so this is how main() learns that files are still
    missing and must not mark the pass as done."""
    def __init__(self):
        self._n = 0
        self._lock = threading.Lock()

    def inc(self):
        with self._lock:
            self._n += 1

    @property
    def count(self):
        with self._lock:
            return self._n


# --- record of permanently unavailable photos -------------------------------
UNAVAILABLE_LOG_PATH = os.path.join(logs_dir, f"unavailable_photos_{SHARD_K}of{SHARD_N}.tsv")
_unavailable_lock = threading.Lock()
_unavailable_seen = set()


def load_unavailable():
    if exists(UNAVAILABLE_LOG_PATH):
        with open(UNAVAILABLE_LOG_PATH, encoding="utf-8") as f:
            next(f, None)  # header
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) >= 2:
                    _unavailable_seen.add((parts[0], parts[1]))
    else:
        with open(UNAVAILABLE_LOG_PATH, "w", encoding="utf-8") as f:
            f.write("species\tfile_stem\turl\treason\n")


def log_unavailable(species_name, file_stem, url, reason):
    key = (species_name, file_stem)
    with _unavailable_lock:
        if key in _unavailable_seen:
            return
        _unavailable_seen.add(key)
        with open(UNAVAILABLE_LOG_PATH, "a", encoding="utf-8") as f:
            f.write(f"{species_name}\t{file_stem}\t{url}\t{reason}\n")


def _download_one(url, tgt_stem, ext, species_name, failure_counter=None):
    try:
        download_image(url, tgt_stem, ext)
    except PermanentlyUnavailable as e:
        print(f"  [unavailable] {tgt_stem}: {e.reason}")
        log_unavailable(species_name, os.path.basename(tgt_stem), url, e.reason)
    except Exception as e:
        print(f"  [failed after retries] {tgt_stem}: {e}")
        if failure_counter is not None:
            failure_counter.inc()
    with _sleep_lock:
        s = current_sleep
    sleep(s / NUM_WORKERS)


# --- observations already on disk (update mode) --------------------------------
OBS_INDEX = None          # observation id -> set of species folders holding its files
SUPERSEDED_LOG_PATH = os.path.join(logs_dir, f"superseded_{SHARD_K}of{SHARD_N}.tsv")
PRUNED_LOG_PATH = os.path.join(logs_dir, f"pruned_{SHARD_K}of{SHARD_N}.tsv")


def build_obs_index():
    """From the manifest of the previous run, or by listing the data folder."""
    index = {}
    if os.path.isfile(manifest_path):
        prefix = dl["data_dir"].rstrip("/") + "/"
        with open(manifest_path, encoding="utf-8", errors="surrogateescape") as f:
            for line in f:
                p = line.rstrip("\n")
                if p.startswith(prefix):
                    parts = p[len(prefix):].split("/")
                    if len(parts) == 2:
                        index.setdefault(parts[1].split("-", 1)[0], set()).add(parts[0])
        print(f"observations on disk (from {manifest_path}): {len(index):,}")
    else:
        for folder in os.listdir(data_path):
            d = os.path.join(data_path, folder)
            if os.path.isdir(d):
                for name in os.listdir(d):
                    if not name.startswith(".") and not name.endswith(".tmp"):
                        index.setdefault(name.split("-", 1)[0], set()).add(folder)
        print(f"observations on disk (listed from {data_path}): {len(index):,}")
    return index


def move_aside(folder, obs_id, dest_root, log_path, reason):
    """Move the files of one observation (and their resized PNGs) out of a species folder."""
    moved = 0
    for src_root, dst_root in ((data_path, dest_root), (png_path, os.path.join(dest_root, "resized"))):
        for f in glob.glob(os.path.join(glob.escape(os.path.join(src_root, folder)), f"{obs_id}-*")):
            if f.endswith(".tmp"):
                continue
            os.makedirs(os.path.join(dst_root, folder), exist_ok=True)
            shutil.move(f, os.path.join(dst_root, folder, os.path.basename(f)))
            moved += 1
    if moved:
        with open(log_path, "a", encoding="utf-8") as lf:
            lf.write(f"{folder}\t{obs_id}\t{moved}\t{reason}\n")
    return moved


def supersede(obs_id, species_name):
    """An observation now identified as species_name: move its files out of any other species folder."""
    key = str(obs_id)
    folders = OBS_INDEX.get(key, set())
    for folder in sorted(folders - {species_name}):
        n = move_aside(folder, key, superseded_path, SUPERSEDED_LOG_PATH, f"now {species_name}")
        if n:
            print(f"  [superseded] observation {key}: {n} file(s) moved out of '{folder}' (now {species_name})")
    OBS_INDEX[key] = {species_name}


def prune_species(im_data_path, species_name, seen):
    """Move files of observations that the full passes no longer returned."""
    on_disk = {name.split("-", 1)[0] for name in os.listdir(im_data_path)
               if not name.startswith(".") and not name.endswith(".tmp")}
    gone = sorted(on_disk - seen)
    for obs_id in gone:
        move_aside(species_name, obs_id, pruned_path, PRUNED_LOG_PATH, "no longer returned by iNaturalist")
    if gone:
        print(f"  [pruned] {species_name}: {len(gone)} observation(s) no longer returned, moved aside")


def existing_stems(im_data_path):
    """'<obs id>-<photo id>' of every complete file already in the folder."""
    return {name.split(".", 1)[0] for name in os.listdir(im_data_path)
            if not name.startswith(".") and not name.endswith(".tmp")}


def extract_images_from_response(data, tgt_path, executor, species_name, have, get_all_images=False,
                                  image_size='medium', failure_counter=None, seen=None):
    if 'results' not in data.keys():
        print("No results in this page — skipping.")
        return

    futures = []
    for obs in data['results']:
        obs_id = obs['id']
        if seen is not None:
            seen.add(str(obs_id))
        if OBS_INDEX is not None:
            supersede(obs_id, species_name)
        photos = obs.get('photos', [])
        for photo in photos:
            url = photo['url']
            photo_id = photo.get('id', 'unk')
            image_name = url.split('/')[-1]
            image_format = image_name.split('.')[-1]
            url_path = '/'.join(url.split('/')[:-1])
            # some photo URLs have an empty extension ("square."); the download URL
            # keeps that form and the local extension is taken from the content
            orig_url = f"{url_path}/{image_size}.{image_format}"

            im_id = f"{obs_id}-{photo_id}"
            if im_id in have:
                continue

            futures.append(executor.submit(_download_one, orig_url, f"{tgt_path}/{im_id}", image_format,
                                           species_name, failure_counter))

            if not get_all_images:
                break

    for f in as_completed(futures):
        f.result()


def fetch_all_pages_for_taxon(taxon_id, place_id, image_size, im_data_path, species_name,
                               get_all_images, executor, captive=False, pbar=None,
                               failure_counter=None, updated_since=None, seen=None):
    id_above = None
    params = {'format': 'json'}
    have = existing_stems(im_data_path)

    while True:
        query = get_query(taxon_id, place_id, id_above=id_above, captive=captive, updated_since=updated_since)
        data = fetch_page(query, params)

        results = data.get('results', [])
        if not results:
            break

        extract_images_from_response(
            data, im_data_path, executor, species_name, have, get_all_images=get_all_images,
            image_size=image_size, failure_counter=failure_counter, seen=seen
        )

        if pbar is not None:
            pbar.update(len(results))

        id_above = max(obs['id'] for obs in results)
        if len(results) < PER_PAGE:
            break


def marker_path(im_data_path, captive):
    return f"{im_data_path}/.done_{'captive' if captive else 'research'}"


def already_done(im_data_path, captive):
    return exists(marker_path(im_data_path, captive))


def marker_time(im_data_path, captive):
    """UTC start time of the pass that wrote the marker (the file's modification time if it holds none)."""
    p = marker_path(im_data_path, captive)
    try:
        with open(p) as f:
            return datetime.fromisoformat(f.read().strip())
    except ValueError:
        return datetime.fromtimestamp(os.path.getmtime(p), tz=timezone.utc)


def mark_done(im_data_path, captive, started):
    p = marker_path(im_data_path, captive)
    with open(p + ".tmp", 'w') as f:
        f.write(started.isoformat())
    os.replace(p + ".tmp", p)


FAILED_LOG_PATH = os.path.join(logs_dir, f"failed_species_{SHARD_K}of{SHARD_N}.log")
CONSECUTIVE_FAILURE_ALERT_THRESHOLD = 5   # this many species failing in a row -> likely systemic, cool down
FAILURE_COOLDOWN_SECONDS = 600            # 10 min pause before resuming


def log_species_failure(species_name, exc):
    try:
        with open(FAILED_LOG_PATH, 'a') as f:
            f.write(f"{time.ctime()}\t{species_name}\t{exc}\n")
    except Exception:
        pass  # logging is best-effort; never let it crash the real work


PASSES = [("research-grade", False), ("captive/cultivated", True)]


def main():
    os.makedirs(data_path, exist_ok=True)
    os.makedirs(logs_dir, exist_ok=True)
    load_unavailable()
    global OBS_INDEX
    if args.update:
        OBS_INDEX = build_obs_index()

    species_data = pd.read_csv(species_data_src)
    all_taxon_ids = species_data['id']
    taxon_species_dict = dict(zip(all_taxon_ids, species_data['name']))

    taxon_ids = shard_taxon_ids(all_taxon_ids)

    print(f"{len(all_taxon_ids)} species in {species_data_src}; "
          f"shard {SHARD_K}/{SHARD_N} on '{socket.gethostname()}' will process {len(taxon_ids)} of them")
    print(f"Using {NUM_WORKERS} concurrent download workers; mode: "
          + ("update" if args.update else "prune (full passes)" if args.prune else "full"))
    print(f"API budget: {dl['api_requests_per_minute']} requests/min, "
          f"{dl['api_requests_per_day']} requests / rolling 24h")
    print(f"Media budget: {MEDIA_HOURLY_BUDGET_BYTES/1024**3:.1f}GB/hour, "
          f"{MEDIA_DAILY_BUDGET_BYTES/1024**3:.1f}GB/rolling day")

    consecutive_failures = 0
    incomplete = 0

    with ThreadPoolExecutor(max_workers=NUM_WORKERS) as executor:
        for taxon_id in taxon_ids:
            species_name = taxon_species_dict[taxon_id]
            im_data_path = f"{data_path}/{species_name}"
            os.makedirs(im_data_path, exist_ok=True)

            get_all_images = True

            try:
                seen = set() if args.prune else None
                complete = True
                for label, captive in PASSES:
                    since = None
                    if already_done(im_data_path, captive=captive) and not args.prune:
                        if not args.update:
                            print(f"[skip] {species_name}: {label} already completed")
                            continue
                        since = marker_time(im_data_path, captive) - UPDATE_MARGIN
                    started = datetime.now(timezone.utc)

                    probe_query = get_query(taxon_id, place_id, captive=captive, updated_since=since)
                    try:
                        probe = fetch_page(probe_query, {'format': 'json'})
                        n_obs = probe.get('total_results', 0)
                    except RequestException:
                        n_obs = 0

                    print(f"Collecting images for {species_name} (~{n_obs} {label} observations"
                          + (f" changed since {since:%Y-%m-%d %H:%M} UTC" if since else "") + ")...")
                    failures = FailureCounter()
                    with tqdm(total=n_obs if n_obs else None) as pbar:
                        fetch_all_pages_for_taxon(
                            taxon_id, place_id, image_size, im_data_path, species_name,
                            get_all_images, executor, captive=captive, pbar=pbar,
                            failure_counter=failures, updated_since=since, seen=seen
                        )
                    # Individual file failures don't raise (see _download_one), so the
                    # pass is only marked done if no file failed; otherwise the next
                    # run retries the missing files.
                    if failures.count:
                        incomplete += 1
                        complete = False
                        print(f"[incomplete] {species_name}: {failures.count} file(s) failed after retries "
                              f"-- NOT marking {label} done, will retry missing files next run")
                    else:
                        mark_done(im_data_path, captive=captive, started=started)

                if args.prune and complete:
                    prune_species(im_data_path, species_name, seen)
                consecutive_failures = 0  # this species succeeded end-to-end

            except Exception as e:
                consecutive_failures += 1
                incomplete += 1
                print(f"[SPECIES FAILED] {species_name}: {e}")
                log_species_failure(species_name, e)

                if consecutive_failures >= CONSECUTIVE_FAILURE_ALERT_THRESHOLD:
                    print(f"{consecutive_failures} species in a row have failed (possible API/network "
                          f"outage); pausing {FAILURE_COOLDOWN_SECONDS}s. Failure log: {FAILED_LOG_PATH}")
                    time.sleep(FAILURE_COOLDOWN_SECONDS)
                    consecutive_failures = 0  # fresh start after the cooldown

                continue  # move on to the next species rather than stopping the whole run

    if incomplete:
        print(f"Done, but {incomplete} species pass(es) are incomplete; run again to retry them.")
        sys.exit(2)
    print("Done!")


if __name__ == "__main__":
    main()
