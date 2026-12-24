import logging
import math
import os
import time
import requests
import numpy as np
from http.cookiejar import DefaultCookiePolicy

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/125.0.0.0 Safari/537.36"
    ),
    "Referer": "https://www.google.com/maps",
    "Accept": "image/webp,image/apng,image/*,*/*;q=0.8",
}

# Share one session across tile fetches so connections get reused (opening a new one per tile was ~2x slower).
# Cookies are blocked so requests look the same as before. Idle connections can go dead between downloads, so retry
# once and time out instead of hanging until gunicorn kills the worker.
SESSION = requests.Session()
SESSION.mount("https://", requests.adapters.HTTPAdapter(pool_connections=1, pool_maxsize=100, max_retries=1))
TILE_TIMEOUT = (5, 10)
SESSION.cookies.set_policy(DefaultCookiePolicy(allowed_domains=[]))

logger = logging.getLogger(__name__)

from concurrent.futures import ThreadPoolExecutor
import io
from PIL import Image
import cv2
import torch
import torch.nn.functional as F
from sidewalk_panorama_tools.torch_geometry import normalized_grid_torch, sampling_grid_torch, wrap_pad_torch

def render_view_torch(equi_img, view, tilt=None):
    """Renders ``view`` of an equirectangular image on the GPU, with the geometry of the shared package.

    The source pixel of every output pixel comes from ``sidewalk_panorama_tools.torch_geometry.sampling_grid_torch``,
    the torch twin of the ``sampling_grid`` the training pipeline renders its crops with (``render_view``), built on
    the same device as the image. Only the ``grid_sample`` call and the rounding are this API's.

    Conventions (the package's): source pixel *i*'s centre is at ``i + 0.5`` and x wraps at the seam.
    ``wrap_pad_torch`` pads one wrapped column on each side and ``normalized_grid_torch`` maps the grid onto that
    padded image for ``align_corners=False``, so ``padding_mode="border"`` only clamps y at the poles, which is what
    the package's ``sample_bilinear`` does.

    Anti-aliasing follows the package's ``render_view``: when ``k = view.reduction_factor(W)`` is above 1 the pano
    is box-reduced k-fold first (``avg_pool2d``, kept in float so there is a single rounding at the end) and
    ``normalized_grid_torch(..., k=k)`` rescales the full-resolution grid onto the reduced pano, with the wrap period
    the reduced width (the package's docs/geometry.md recipe). For the 8192 px pano and 2048 px 90 degree view
    /process uses, k = 1 and nothing is reduced.

    Args:
        equi_img (numpy.ndarray): (H, W, 3) uint8 equirectangular image (rig frame).
        view (sidewalk_panorama_tools.geometry.View): the camera, from ``label_view``.
        tilt (numpy.ndarray or None): the 3x3 rig-tilt matrix from ``label_view``, or None for no correction.

    Returns:
        numpy.ndarray: (view.height, view.width, 3) uint8 perspective image, rounded like ``render_view``.

    Example::

        view, tilt = label_view(0.5, 0.6, 90, 2048, camera_pitch=3, beta=0.95)
        image = render_view_torch(pano_bgr, view, tilt)  # label at (1024, 1024)
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    h, w = equi_img.shape[:2]
    img = torch.from_numpy(np.ascontiguousarray(equi_img)).to(device).permute(2, 0, 1).unsqueeze(0)
    sx, sy = sampling_grid_torch(view, tilt, w, h, device=device)
    k = view.reduction_factor(w)
    if k > 1:
        img = F.avg_pool2d(img.float(), kernel_size=k, stride=k)
    # Pad while still uint8 at k = 1, so a request holds one full-size float pano, not two.
    img = wrap_pad_torch(img).float()
    grid = normalized_grid_torch(sx, sy, w, h, k=k)
    persp = F.grid_sample(img, grid, mode="bilinear", padding_mode="border", align_corners=False)
    return persp[0].permute(1, 2, 0).round().clamp(0, 255).byte().cpu().numpy()


# A frame that is not 2:1 is not a full panorama: the check training makes (sidewalk-validator-ai read_store_panorama).
MAX_ASPECT_ERROR = 0.01

# Google answers a tile past the panorama's edge, and every tile of a panorama it no longer has, with a 200 and an
# all-black image. Anything else that isn't an image (a timeout, a 429, a 5xx) says nothing about the panorama.
TILE_SIZE = 512
TILE_ATTEMPTS = 3
TILE_RETRY_WAIT = 0.5
# No new tile request starts this long after the first, so a slow Google can't reach gunicorn's 120 s worker timeout,
# which would kill the worker and reload every model.
DOWNLOAD_BUDGET = 45


# How far, in gray levels, a repeat of the panorama's first columns may be from them. 14 old panoramas (2026-12): 0.05 to
# 0.82, against 8 or more for any other columns.
MAX_REPEAT_DIFFERENCE = 2
# Where such a repeat may start, in columns, before the panorama's width counts as unknown: a scene with almost no
# contrast matches itself everywhere.
MAX_WIDTH_DOUBT = 32


class TileUnavailable(Exception):
    """Google gave no usable answer for a tile, so the panorama can't be told from a missing or a smaller one."""


class TileRefused(TileUnavailable):
    """Google answered 400 or 404: it doesn't know this panorama id. Not worth retrying."""


# A narrower image is somebody's resized copy, whose width says nothing about the panorama's own.
MIN_NATIVE_WIDTH = 5000


def frame_problem(width, height, recorded_size=None):
    """Why an image of this size can't be read as the whole panorama, or None if it can.

    A normalized x, y only points at the labeled spot in an image that covers the whole sphere. Some files in the pano
    store don't: a 13312x6656 file of a 16384x8192 panorama is its top-left 81%, and a 16384x8192 file of a
    13312x6656 panorama has black filler on the right and bottom (issue #32). Street View panoramas come in halvings of
    one full size, so an image of the right panorama is the recorded width times a power of two (a smaller or larger
    copy is fine), and those two mix-ups, 13:16, never are. An image under MIN_NATIVE_WIDTH passes unless it isn't 2:1:
    a 4096 px copy is made from panoramas of any width.

    Args:
        width, height (int): the image's size.
        recorded_size (tuple or None): the panorama's (width, height) as the website recorded it, if known.

    Example::

        frame_problem(13312, 6656, (16384, 8192))  # "13312x6656 is not the recorded 16384x8192 frame"
        frame_problem(8192, 4096, (16384, 8192))   # None: a half-size copy of the whole panorama
    """
    if height <= 0 or abs(width / height - 2) >= MAX_ASPECT_ERROR:
        return f"{width}x{height} is not 2:1"
    if width < TILE_SIZE:
        return f"{width}x{height} is too small"
    if recorded_size is not None and width >= MIN_NATIVE_WIDTH:
        halvings = math.log2(recorded_size[0] / width)
        if abs(halvings - round(halvings)) > 0.01:
            return f"{width}x{height} is not the recorded {recorded_size[0]}x{recorded_size[1]} frame"
    return None


# How far apart the two edge columns of a panorama may be, in units of the usual step between neighboring columns.
# On 15,552 full-size store files of known size (2026-12), all 201 wrong-frame ones were above 5.8, and all but 3 of the
# 15,351 others below 4 (99.9% below 2.5). Those 3 have the right frame and a black tile at an edge; MAX_STORE_WIDTH
# clears them.
MAX_SEAM_STEP = 4.0

# The widest panorama Google has. A store file this wide can't be a cut-off one, only a smaller one padded with black.
MAX_STORE_WIDTH = 16384

# The brightest a pixel of black filler gets (JPEG bleeds a little of the picture into it).
MAX_FILLER = 8

# The share of the middle rows that may be blank (one color all the way around, to within MAX_ROW_SPREAD gray levels).
# None of those store files had a single blank row there, except one whose middle is all black.
MAX_BLANK_ROWS = 0.05
MAX_ROW_SPREAD = 4


def edge_samples(image):
    """Gray values in every 4th of the middle half of the rows: (edges, left, right). ``edges`` holds the image's first
    and last column; ``left`` and ``right`` hold 400 columns spread over the image and the ones next to them."""
    height, width = image.shape[:2]
    at = np.linspace(1, width - 3, 400).astype(int)
    columns = image[height // 4:3 * height // 4:4, np.concatenate([[0, width - 1], at, at + 1])]
    gray = cv2.cvtColor(np.ascontiguousarray(columns), cv2.COLOR_BGR2GRAY).astype(np.float32)
    return gray[:, :2], gray[:, 2:402], gray[:, 402:]


def seam_step(image):
    """How open the seam of an equirectangular image is: the mean difference between its first and last columns, over
    the median difference between neighboring columns, in the middle half of the rows. About 1 when the image covers
    the full circle, since the two edge columns are then neighbors too.

    This finds a wrong frame without knowing the panorama's real size: a cut-off panorama ends somewhere else than it
    starts, and one padded with black ends in black. sidewalk-panorama-tools' ``seam_mae`` is the same idea; that is
    an absolute difference over all rows with no limit set, so a dark or a busy scene shifts it, and here it leaves less
    room between the two groups.

    Example: seam_step(whole_pano) -> 1.0; seam_step(whole_pano[:6656, :13312]) -> 17 or so.
    """
    edges, left, right = edge_samples(image)
    usual = np.median(np.abs(left - right).mean(axis=0))
    return float(np.abs(edges[:, 0] - edges[:, 1]).mean() / max(usual, 0.25))  # the floor avoids dividing by zero


def image_problem(image, recorded_size=None, max_width=None):
    """Why a decoded image isn't the whole panorama, or None if it is: its size, then its middle rows, then its seam.

    The seam is checked even when the size fits the recorded one, since the record was wrong in the same way as the
    file for some panoramas in the past.

    Args:
        image (numpy.ndarray): (H, W, 3) uint8 BGR image.
        recorded_size (tuple or None): see ``frame_problem``.
        max_width (int or None): how wide the source's panoramas get at most. An image that wide with picture at both
            its edges is neither cut off nor padded, so a step at its seam is its own (a missing tile there, or an
            exposure that drifts around the circle) and x and y point at the right spot.
    """
    problem = frame_problem(image.shape[1], image.shape[0], recorded_size)
    if problem is not None:
        return problem
    edges, left, _ = edge_samples(image)
    blank = float((np.ptp(left, axis=1) <= MAX_ROW_SPREAD).mean())
    if blank > MAX_BLANK_ROWS:
        return f"{blank:.0%} of its middle rows are blank"
    step = seam_step(image)
    whole_circle = image.shape[1] == max_width and (edges <= MAX_FILLER).mean(axis=0).max() < 0.5
    if step > MAX_SEAM_STEP and not whole_circle:
        return f"its edges don't meet (seam step {step:.1f}), so it is cut off or padded"
    return None


def panorama_width(canvas):
    """The width of the panorama in a canvas of whole tiles, where it starts at the top left; its height is half that.

    A panorama that ends inside a tile is followed by black below it and, on its right, by a repeat of its own first
    columns up to the tile's end (a 3328 px one comes as 3584 px). Black at the bottom may also be the panorama's own,
    so only the repeat tells its width. Raises TileUnavailable if that can't be told, or if there is no picture.
    """
    width = canvas.shape[1]
    filled = np.flatnonzero(canvas.max(axis=(1, 2)) > MAX_FILLER)
    if not len(filled):
        raise TileUnavailable("every tile is black now")
    bottom = int(filled[-1]) + 1
    if 2 * bottom > width - 16:  # its height fits, to within a repeat too narrow to matter
        return width
    rows = np.ascontiguousarray(canvas[:bottom:8])
    repeats = {start: cv2.absdiff(rows[:, start:], rows[:, :width - start]).mean()
               for start in range(width - TILE_SIZE + 2, width - 14, 2)}
    starts = [start for start, difference in repeats.items() if difference < MAX_REPEAT_DIFFERENCE]
    if not starts:
        return width
    if starts[-1] - starts[0] > MAX_WIDTH_DOUBT:
        raise TileUnavailable("its width can't be told: it has almost no contrast")
    return min(starts, key=repeats.get)


def jpeg_is_whole(data):
    """Whether a JPEG file's bytes hold its end marker, FF D9. Only looked for after the header, where a thumbnail has
    one of its own; the picture's data can't contain it, and other bytes may follow it."""
    at = 2
    while data[at:at + 1] == b"\xff" and data[at + 1:at + 2] != b"\xda":  # the header's segments, up to the picture
        at += 2 + int.from_bytes(data[at + 2:at + 4], "big")
    return data.find(b"\xff\xd9", at) >= 0


def read_store_file(path):
    """(image, problem) for a path in the pano store, laid out <store>/<city>/<id[:2]>/<id>.jpg: (array, None),
    (None, None) if there is no such file, or (None, problem) if that can't be told now: the file doesn't decode or was
    cut short, or the store has dropped off (an I/O error, or an empty folder where it is mounted)."""
    try:
        with open(path, "rb") as f:
            data = f.read()
    except FileNotFoundError:
        store = os.path.dirname(os.path.dirname(os.path.dirname(path)))
        try:
            gone = not any(os.scandir(store))
        except OSError:
            gone = True
        return None, f"the pano store {store} is empty or missing" if gone else None
    except OSError as e:
        return None, f"{type(e).__name__}: {e}"
    if data[:2] == b"\xff\xd8" and not jpeg_is_whole(data):
        return None, "cut short: no JPEG end marker"  # imdecode refuses it too, but imread would fill in gray
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR) if data else None
    return image, "unreadable" if image is None else None


class Panorama:
    """A panorama as an 8192x4096 BGR array, from the store or from Google.

    After construction either ``panorama_image`` is set and covers the whole sphere, or it is None and ``failure``
    says why: ``"missing"`` (Google has no such panorama, and the store has no whole copy, so trying again can't help),
    or ``"unavailable"`` (another try may work: Google didn't answer properly, or the store couldn't be read).

    Args:
        pano_id (str): the Street View panorama id.
        cached_image_path (str or None): where the pano store would keep it.
        recorded_size (tuple or None): the panorama's (width, height) as the website recorded it, if known.
    """
    def __init__(self, pano_id, cached_image_path=None, recorded_size=None):
        self.pano_id = pano_id
        self.panorama_image = None
        self.image_source = None
        self.failure = None
        self.recorded_size = recorded_size

        start = time.perf_counter()
        unreadable = False
        native = None

        # Attempt to read a cached image. If there is none, or it isn't the whole panorama, download directly.
        if cached_image_path is not None:
            try:
                cached, problem = read_store_file(cached_image_path)
                unreadable = problem is not None
                if cached is not None:
                    problem = image_problem(cached, recorded_size, max_width=MAX_STORE_WIDTH)
            except Exception as e:  # as for a download, below
                logger.exception("Check of the store file for panorama %s failed", pano_id)
                cached, problem, unreadable = None, type(e).__name__, True
            if problem is not None:
                logger.warning("Bad store file for panorama %s: %s (%s); trying Google", pano_id, problem,
                               cached_image_path)
            elif cached is not None:
                native = cached.shape[1], cached.shape[0]
                self.panorama_image = cv2.resize(cached, (8192, 4096), interpolation=cv2.INTER_LINEAR)
                self.image_source = "cache"

        if self.panorama_image is None:
            try:
                image = self._fetch_panorama()
                # Only its own shape and seam: a whole panorama is good at any size, and Google's is the current one.
                problem = None if image is None else image_problem(image)
                if image is None:
                    self.failure = "unavailable" if unreadable else "missing"
                elif problem:
                    logger.warning("Bad download for panorama %s: %s", pano_id, problem)
                    self.failure = "unavailable"
                else:
                    native = image.shape[1], image.shape[0]
                    self.panorama_image = cv2.resize(image, (8192, 4096), interpolation=cv2.INTER_LINEAR)
                    self.image_source = "download"
            except TileUnavailable as e:
                logger.warning("Google gave no usable answer for panorama %s: %s", pano_id, e)
                self.failure = "unavailable"
            except Exception:  # e.g. an answer Google never gave before; a label should wait for a fix, not be lost
                logger.exception("Download of panorama %s failed", pano_id)
                self.failure = "unavailable"

        elapsed = time.perf_counter() - start
        where = self.image_source or ("no usable copy: " + self.failure)
        size = f" {native[0]}x{native[1]}" if native else ""
        print(f"[Panorama] {pano_id} {where}{size} in {elapsed:.3f}s (store path {cached_image_path})")

    def _fetch_tile(self, x, y, zoom):
        """The (512, 512, 3) RGB tile, or None if it is all black (past the edge, or no such panorama). Raises
        TileUnavailable if Google doesn't answer with an image, after TILE_ATTEMPTS tries or DOWNLOAD_BUDGET."""
        url = (
            f"https://streetviewpixels-pa.googleapis.com/v1/tile"
            f"?cb_client=maps_sv.tactile&panoid={self.pano_id}"
            f"&x={x}&y={y}&zoom={zoom}"
        )
        problem = None
        for attempt in range(TILE_ATTEMPTS):
            if attempt:
                time.sleep(TILE_RETRY_WAIT * 2 ** (attempt - 1))
            if time.monotonic() > self.deadline:
                problem = f"out of time ({problem or 'not asked'})"
                break
            try:
                response = SESSION.get(url, headers=HEADERS, timeout=TILE_TIMEOUT)
                if response.status_code == 200:
                    tile = np.asarray(Image.open(io.BytesIO(response.content)).convert("RGB"))
                    if tile.shape[:2] == (TILE_SIZE, TILE_SIZE):
                        return tile if tile.any() else None
                    problem = f"a {tile.shape[1]}x{tile.shape[0]} tile"
                    continue
                problem = f"status {response.status_code}"
                if response.status_code in (400, 404):
                    raise TileRefused(problem)
            except TileRefused:
                raise
            except Exception as e:  # a network error, or a body that isn't a whole image
                problem = f"{type(e).__name__}: {e}"
        raise TileUnavailable(f"tile x={x} y={y} zoom={zoom}: {problem}")

    def _tile_columns(self, zoom):
        """How many columns of tiles the panorama has at ``zoom``, or None if it has none there. Walks right along a row
        near the middle, where a panorama always has content, until a tile is black or the grid ends."""
        x, y = 5, 2
        try:
            if self._fetch_tile(x, y, zoom) is None:
                return None
        except TileRefused:
            return None
        while x + 1 < 2 ** zoom and self._fetch_tile(x + 1, y, zoom) is not None:
            x += 1
        return x + 1

    def _fetch_panorama(self):
        """The whole panorama as a BGR array at zoom 4 (or 3, the largest some old ones have), or None if Google has
        no such panorama. Raises TileUnavailable rather than return one with a tile missing."""
        self.deadline = time.monotonic() + DOWNLOAD_BUDGET
        for zoom in (4, 3):
            columns = self._tile_columns(zoom)
            if columns is not None:
                break
        else:
            return None

        rows = (columns + 1) // 2  # the frame is 2:1 and the tiles square; the last row and column may be part filler
        cells = [(x, y) for y in range(rows) for x in range(columns)]
        with ThreadPoolExecutor(max_workers=100) as executor:
            tiles = list(executor.map(lambda cell: self._fetch_tile(*cell, zoom), cells))
        canvas = np.zeros((rows * TILE_SIZE, columns * TILE_SIZE, 3), dtype=np.uint8)
        for (x, y), tile in zip(cells, tiles):
            if tile is not None:
                canvas[y * TILE_SIZE:(y + 1) * TILE_SIZE, x * TILE_SIZE:(x + 1) * TILE_SIZE] = tile

        width = panorama_width(canvas)
        return cv2.cvtColor(canvas[:width // 2, :width], cv2.COLOR_RGB2BGR)

    def get_equi(self):
        return self.panorama_image

    def to_perspective_image(self, view, tilt=None):
        """
        Renders a perspective view of the panorama (see ``render_view_torch``).

        Args:
            view (sidewalk_panorama_tools.geometry.View): the camera, from ``label_view``.
            tilt (numpy.ndarray or None): the rig-tilt matrix from ``label_view``, or None for no correction.

        Returns:
            numpy.ndarray: Perspective image, or None if the panorama failed to load.
        """
        if self.panorama_image is None:
            return None
        return render_view_torch(self.panorama_image, view, tilt)
