"""Panorama loading: only an image of the whole panorama is ever used (issue #32).

A synthetic panorama stands in for the store's files and, cut into tiles, for Google's tile server, so nothing here
touches the network."""

import io
import types

import cv2
import numpy as np
import pytest
from PIL import Image

from sidewalk_ai_api import panorama as pano_module
from sidewalk_ai_api.panorama import Panorama, frame_problem, seam_step

TILE = 512


def whole_pano(width):
    """A textured (width / 2, width, 3) panorama whose left and right edges meet, never black."""
    xx = np.arange(width) * 2 * np.pi / width
    yy = np.arange(width // 2)[:, None] / width
    wave = np.sin(7 * xx) + 0.6 * np.sin(23 * xx + 9 * yy) + 0.4 * np.cos(61 * xx - 20 * yy) + yy
    image = (110 + 35 * wave)[..., None] * [1.0, 0.9, 0.8]
    noise = np.random.default_rng(0).normal(0, 2, image.shape)
    return np.clip(image + noise, 20, 255).astype(np.uint8)


# At a quarter of the real sizes, to keep the tests quick; every check is about proportions.
FULL = whole_pano(4096)
CUT_OFF = FULL[:1664, :3328]           # what the store holds for some 16384 px panoramas
PADDED = np.zeros_like(FULL)           # and for some 13312 px ones
PADDED[:1664, :3328] = whole_pano(3328)


def with_seam_step(whole, drift=0.25):
    """A whole panorama whose exposure drifts around the circle, so that its edges don't match although nothing is
    missing."""
    return np.clip(whole * np.linspace(1 - drift, 1 + drift, whole.shape[1])[None, :, None], 20, 255).astype(np.uint8)


class Google:
    """Stands in for the shared session: serves ``pano`` as zoom-4 tiles as Google does: black past its edge, but with
    the panorama's first columns repeated in what is left of its last column of tiles, and a near-black row under its
    bottom edge (JPEG bleed). ``answers`` maps (x, y) to a list of statuses or exceptions given before the real tile."""
    def __init__(self, pano=None, answers=None, zoom=4):
        self.pano, self.answers, self.zoom, self.calls = pano, answers or {}, zoom, 0
        if pano is not None:
            self.pano = np.concatenate([pano, pano[:, :-pano.shape[1] % TILE]], axis=1)
            self.pano = np.concatenate([self.pano, np.full_like(self.pano[:1], 3)])

    def get(self, url, **kwargs):
        self.calls += 1
        query = dict(part.split("=") for part in url.split("?")[1].split("&"))
        x, y = int(query["x"]), int(query["y"])
        queue = self.answers.get((x, y), [])
        if queue:
            answer = queue[0] if len(queue) == 1 and queue[0] == "forever" else queue.pop(0)
            if answer == "forever":
                raise TimeoutError("read timed out")
            if isinstance(answer, Exception):
                raise answer
            return types.SimpleNamespace(status_code=answer, content=b"")
        tile = np.zeros((TILE, TILE, 3), dtype=np.uint8)
        if self.pano is not None and int(query["zoom"]) == self.zoom:
            part = self.pano[y * TILE:(y + 1) * TILE, x * TILE:(x + 1) * TILE]
            tile[:part.shape[0], :part.shape[1]] = part
        body = io.BytesIO()
        Image.fromarray(tile).save(body, format="PNG")
        return types.SimpleNamespace(status_code=200, content=body.getvalue())


@pytest.fixture
def google(monkeypatch):
    """Installs a Google stand-in: google(pano, answers) -> the stand-in. Without a call, Google has nothing."""
    monkeypatch.setattr(pano_module, "TILE_RETRY_WAIT", 0)

    def install(pano=None, answers=None, zoom=4):
        stub = Google(pano, answers, zoom)
        monkeypatch.setattr(pano_module, "SESSION", stub)
        return stub

    install()
    return install


@pytest.fixture
def store(tmp_path):
    def save(image):
        path = str(tmp_path / "pano.jpg")
        cv2.imwrite(path, image, [cv2.IMWRITE_JPEG_QUALITY, 90])
        return path
    return save


# --- frame checks ----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("width, height, recorded, ok", [
    (16384, 8192, None, True), (13312, 6656, None, True),
    (16384, 8192, (16384, 8192), True), (13312, 6656, (13312, 6656), True),
    (8192, 4096, (16384, 8192), True), (4096, 2048, (16384, 8192), True),   # smaller copies of the whole panorama
    (13312, 6656, (3328, 1664), True), (6656, 3328, (13312, 6656), True),
    (13312, 6656, (16384, 8192), False),                                     # cut off
    (16384, 8192, (13312, 6656), False), (16384, 8192, (3328, 1664), False),  # padded with black
    (8192, 4096, (13312, 6656), False),
    (4096, 2048, (13312, 6656), True),                                       # a resized copy: its seam decides
    (13312, 8192, None, False), (16384, 6656, (16384, 8192), False), (100, 0, None, False), (2, 1, None, False),
])
def test_frame_problem(width, height, recorded, ok):
    assert (frame_problem(width, height, recorded) is None) is ok


def test_seam_step_tells_whole_panoramas_from_wrong_frames():
    assert seam_step(FULL) < 2 and seam_step(whole_pano(3328)) < 2
    assert seam_step(CUT_OFF) > pano_module.MAX_SEAM_STEP
    assert seam_step(PADDED) > pano_module.MAX_SEAM_STEP
    assert np.isfinite(seam_step(np.full((4096, 8192, 3), 80, dtype=np.uint8)))


def test_the_seam_limit_lies_between_sound_and_wrong_frame_files():
    """Of 15,552 store files, the sound ones without a missing tile at an edge scored up to 3.9 and the wrong-frame
    ones from 5.8."""
    sound, wrong = with_seam_step(FULL, 0.02), with_seam_step(FULL, 0.04)
    assert 3.0 < seam_step(sound) < 3.9 and 4.5 < seam_step(wrong) < 5.8
    assert pano_module.image_problem(sound) is None
    assert "edges don't meet" in pano_module.image_problem(wrong)


def test_a_low_contrast_panorama_is_not_blank():
    """Fog, say: rows that are almost one color are still picture."""
    faint = np.round((FULL - FULL.mean()) / 14 + 120).astype(np.uint8)
    spread = np.ptp(faint[512:1536], axis=1)
    assert pano_module.MAX_ROW_SPREAD < spread.min() and np.median(spread) <= 12
    assert pano_module.image_problem(faint) is None


def test_a_blank_middle_is_a_problem():
    """Filler in the middle rows: both edges are filler too, so the seam alone would look closed."""
    grey_below = FULL.copy()
    grey_below[1200:] = 128                          # a cut-short JPEG, decoded and saved again
    small_in_large = np.zeros_like(FULL)
    small_in_large[:416, :832] = whole_pano(832)     # a 3328 px panorama in a 13312 px canvas or larger
    for bad in (grey_below, small_in_large, np.zeros_like(FULL), np.full_like(FULL, 80)):
        assert "blank" in pano_module.image_problem(bad)
    assert pano_module.image_problem(FULL) is None


# --- the store ------------------------------------------------------------------------------------------------------

def test_a_whole_store_file_is_used_unchanged(google, store):
    stub, path = google(), store(FULL)
    pano = Panorama("p", path, (16384, 8192))
    assert (pano.image_source, pano.failure, stub.calls) == ("cache", None, 0)
    expected = cv2.resize(cv2.imread(path), (8192, 4096), interpolation=cv2.INTER_LINEAR)
    assert np.array_equal(pano.panorama_image, expected)


@pytest.mark.parametrize("bad, recorded", [
    (CUT_OFF, (16384, 8192)), (CUT_OFF, (13312, 6656)), (CUT_OFF, None), (PADDED, (13312, 6656)), (PADDED, (16384, 8192)),
    (np.zeros_like(FULL), None), (PADDED, None), (FULL[:1250], None)])
def test_a_wrong_frame_store_file_is_never_used(google, store, caplog, bad, recorded):
    """With or without the recorded size: Google's panorama is used instead, and if it has none there is no panorama at
    all. Either way the log names the file, so the store can be repaired."""
    path = store(bad)
    pano = Panorama("badpano", path, recorded)
    assert pano.panorama_image is None and pano.failure == "missing"
    assert "badpano" in caplog.text and path in caplog.text

    whole = whole_pano(6656 if bad is PADDED else 8192)
    google(whole)
    pano = Panorama("badpano", path, recorded)
    assert (pano.image_source, pano.failure) == ("download", None)
    assert np.array_equal(pano.panorama_image, cv2.resize(whole[..., ::-1], (8192, 4096), interpolation=cv2.INTER_LINEAR))


@pytest.fixture
def full_width(monkeypatch):
    """Makes the 4096 px test panoramas as wide as the store's widest."""
    monkeypatch.setattr(pano_module, "MAX_STORE_WIDTH", 4096)


def test_only_googles_widest_panoramas_are_exempt_from_the_seam_check():
    assert pano_module.MAX_STORE_WIDTH == 16384   # a 13312 px file can be a cut-off 16384 px panorama


def test_a_full_width_store_file_with_a_step_at_its_seam_is_used(google, store, full_width):
    """A file of Google's largest size with picture at both its edges has the right frame, so its label isn't given up
    when Google no longer has the panorama. 3 of 15,552 store files are like that, with a black tile at an edge."""
    missing_tile = FULL.copy()
    missing_tile[1024:1280, -256:] = 0
    for image in (with_seam_step(FULL), missing_tile):
        assert seam_step(image) > pano_module.MAX_SEAM_STEP
        assert Panorama("p", store(image)).image_source == "cache"
    assert Panorama("p", store(PADDED)).failure == "missing"   # black at its right edge
    assert Panorama("p", store(np.fliplr(PADDED))).failure == "missing"   # and at its left


def test_a_narrower_store_file_with_a_step_at_its_seam_is_not_used(google, store):
    """It can't be told from a cut-off one."""
    assert Panorama("p", store(with_seam_step(FULL))).failure == "missing"


@pytest.mark.parametrize("share", [0.15, 0.3, 0.6, 0.9, 0.999])
def test_a_store_file_cut_short_is_never_used(google, tmp_path, caplog, share):
    """An interrupted copy can be made again, so the label is tried again. ``cv2.imdecode`` refuses it too, so only the
    log tells that the end marker was missed; ``cv2.imread`` would give an image that is grey below the cut."""
    path = tmp_path / "pano.jpg"
    body = cv2.imencode(".jpg", FULL)[1].tobytes()
    path.write_bytes(body[:int(len(body) * share)])
    assert Panorama("p", str(path)).failure == "unavailable" and "cut short" in caplog.text
    google(whole_pano(8192))
    assert Panorama("p", str(path)).image_source == "download"


def test_the_jpeg_end_marker_is_told_from_other_bytes(google, tmp_path, caplog):
    """A thumbnail in the header has a marker of its own, and anything may follow the real one."""
    path = tmp_path / "pano.jpg"
    body = cv2.imencode(".jpg", FULL)[1].tobytes()
    header = b"\xff\xe1\x00\x0cExif\x00\x00\xff\xd8\xff\xd9"
    path.write_bytes(body[:2] + header + body[2:40000])
    assert Panorama("p", str(path)).failure == "unavailable" and "cut short" in caplog.text
    path.write_bytes(body[:2] + header + body[2:] + bytes(70000))
    assert Panorama("p", str(path)).image_source == "cache"


def test_an_unexpected_error_on_a_store_file_is_retryable(google, store, monkeypatch, caplog):
    monkeypatch.setattr(pano_module, "seam_step", lambda *a: 1 / 0)
    assert Panorama("p", store(FULL)).failure == "unavailable"
    assert "ZeroDivisionError" in caplog.text


def test_a_tiny_store_file_is_not_used(google, store):
    assert Panorama("p", store(np.full((1, 2, 3), 90, dtype=np.uint8))).failure == "missing"


def test_the_recorded_size_is_checked_on_the_store_file(google, store, monkeypatch):
    """A 13312 px file whose edges happen to meet, of a panorama recorded at 16384 px."""
    monkeypatch.setattr(pano_module, "MIN_NATIVE_WIDTH", 3000)
    path = store(whole_pano(3328))
    assert Panorama("p", path, (4096, 2048)).failure == "missing"
    assert Panorama("p", path, (3328, 1664)).image_source == "cache"


@pytest.mark.parametrize("error", [OSError(5, "Input/output error"), OSError(116, "Stale file handle")])
def test_a_store_error_is_not_a_missing_file(google, monkeypatch, error):
    def fail(*args, **kwargs):
        raise error
    monkeypatch.setattr(pano_module, "open", fail, raising=False)
    assert Panorama("p", "/store/city/ab/abc.jpg").failure == "unavailable"


def test_a_store_that_dropped_off_is_not_a_missing_panorama(google, tmp_path):
    """An unmounted store is an empty folder. A panorama only it holds must be tried again, not given up."""
    path = tmp_path / "chicago-il" / "ab" / "abc.jpg"
    assert Panorama("abc", str(path)).failure == "unavailable"
    assert Panorama("abc", str(tmp_path / "gone" / "chicago-il" / "ab" / "abc.jpg")).failure == "unavailable"
    (tmp_path / "chicago-il").mkdir()
    assert Panorama("abc", str(path)).failure == "missing"


def test_an_unreadable_store_file_is_retryable(google, tmp_path):
    path = tmp_path / "pano.jpg"
    path.write_bytes(b"not a jpeg")
    assert Panorama("p", str(path)).failure == "unavailable"


# --- the download ---------------------------------------------------------------------------------------------------

def test_no_such_panorama_is_missing(google):
    assert Panorama("p").failure == "missing"
    for status in (400, 404):
        stub = google(answers={(5, 2): [status] * 10})
        assert Panorama("p").failure == "missing" and stub.calls == 2  # one try at each zoom


@pytest.mark.parametrize("width", [8192, 6656, 3648])  # the last ends inside a tile, both ways
def test_a_download_is_the_exact_frame(google, width):
    whole = whole_pano(width)
    google(whole)
    image = Panorama.__new__(Panorama)
    image.pano_id = "p"
    assert np.array_equal(image._fetch_panorama(), whole[..., ::-1])


@pytest.mark.parametrize("floor", [3500, 3900])
def test_a_black_floor_stays_part_of_the_panorama(google, floor):
    """Some panoramas are black at the bottom; cropping that away would stretch the rest."""
    whole = whole_pano(8192)
    whole[floor:] = 0
    google(whole)
    assert np.array_equal(Panorama("p").panorama_image[:floor], whole[:floor, :, ::-1])


@pytest.mark.parametrize("dark_rows", [0, 1, 20, 66, 200])
def test_an_old_panorama_is_the_exact_frame_at_zoom_3(google, dark_rows):
    """Google fills the rest of its last tiles with the panorama's first 256 columns, which are not part of it."""
    whole = whole_pano(3328)
    whole[1664 - dark_rows:] = 0
    google(whole, zoom=3)
    pano = Panorama("p", recorded_size=(3328, 1664))
    assert pano.image_source == "download"
    assert np.array_equal(pano.panorama_image, cv2.resize(whole[..., ::-1], (8192, 4096), interpolation=cv2.INTER_LINEAR))


def test_the_width_of_a_faint_panorama_is_the_best_match_of_its_repeat():
    """With little contrast, columns next to the repeat's start match too."""
    old = np.round((whole_pano(3328) - 110.0) / 5 + 110).astype(np.uint8)
    canvas = np.zeros((2048, 3584, 3), dtype=np.uint8)
    canvas[:1664] = np.concatenate([old, old[:, :256]], axis=1)
    assert cv2.absdiff(canvas[:1664, 3326:], canvas[:1664, :258]).mean() < pano_module.MAX_REPEAT_DIFFERENCE
    assert pano_module.panorama_width(canvas) == 3328


def test_black_rows_do_not_make_a_repeat():
    """They match any others, so only rows with picture are compared."""
    canvas = whole_pano(8192)
    canvas[400:] = 0
    assert pano_module.panorama_width(canvas) == 8192


def test_a_download_whose_width_cannot_be_told_is_retryable():
    """With no contrast and a black floor, it matches a repeat of its own first columns at any width."""
    canvas = np.full((4096, 8192, 3), 90, dtype=np.uint8)
    assert pano_module.panorama_width(canvas) == 8192
    canvas[3900:] = 0
    with pytest.raises(pano_module.TileUnavailable, match="width can't be told"):
        pano_module.panorama_width(canvas)


@pytest.mark.parametrize("cell", [(0, 3), (15, 3)])
def test_a_black_hole_at_the_edge_of_a_download_is_seen(google, cell):
    """Unlike a store file, a download can be tried again."""
    whole = whole_pano(8192)
    whole[cell[1] * TILE:(cell[1] + 1) * TILE, cell[0] * TILE:(cell[0] + 1) * TILE] = 0
    google(whole)
    assert Panorama("p").failure == "unavailable"


def test_unusable_tiles_are_a_retryable_failure(google):
    """Never an exception out of Panorama, which would be a 500."""
    stub = google(whole_pano(8192))
    real = stub.get

    def black_after_the_walk(url, **kwargs):
        stub.pano = None if stub.calls >= 11 else stub.pano
        return real(url, **kwargs)
    stub.get = black_after_the_walk
    assert Panorama("p").failure == "unavailable"

    def small(url, **kwargs):
        body = io.BytesIO()
        Image.new("RGB", (256, 256), (90, 90, 90)).save(body, format="PNG")
        return types.SimpleNamespace(status_code=200, content=body.getvalue())
    stub.get = small
    assert Panorama("p").failure == "unavailable"


def test_an_unexpected_error_is_a_retryable_failure_with_a_traceback(google, monkeypatch, caplog):
    google(whole_pano(8192))
    monkeypatch.setattr(pano_module, "seam_step", lambda *a: 1 / 0)
    assert Panorama("p").failure == "unavailable"
    assert "ZeroDivisionError" in caplog.text


def test_the_walk_stops_at_the_widest_panorama(google):
    """Even if Google never gave a black tile."""
    stub = google(np.tile(whole_pano(8192), (1, 3, 1)))
    Panorama("p")
    assert stub.calls == 11 + 16 * 8


@pytest.mark.parametrize("cell", [(5, 2), (9, 2), (15, 2), (3, 6), (15, 7)])
@pytest.mark.parametrize("answer", ["forever", 503, 429, 403])
def test_a_tile_google_does_not_answer_for_never_gives_a_panorama(google, cell, answer):
    """Not a missing panorama (the website would never try the label again), not one cut off at that tile, and not one
    with a black hole in it."""
    google(whole_pano(8192), {cell: ["forever"] if answer == "forever" else [answer] * 10})
    pano = Panorama("p")
    assert pano.panorama_image is None and pano.failure == "unavailable"


def test_a_passing_tile_failure_is_retried(google):
    whole = whole_pano(8192)
    google(whole, {(5, 2): [503], (9, 2): [TimeoutError()], (3, 6): [500, 500]})
    assert np.array_equal(Panorama("p").panorama_image, whole[..., ::-1])


def test_a_whole_download_of_another_size_is_used(google):
    """A whole panorama is good at any size: x and y are fractions of it."""
    google(whole_pano(6656))
    assert Panorama("p", recorded_size=(16384, 8192)).image_source == "download"


@pytest.mark.parametrize("column", [11, 13])
def test_a_false_black_tile_never_gives_a_narrower_panorama(google, column):
    """Google answering black once in the walk along the row would end the panorama there; its open seam shows it."""
    stub = google(whole_pano(8192))
    real = stub.get
    monkey = {"left": 1}

    def get(url, **kwargs):
        response = real(url, **kwargs)
        if f"&x={column}&y=2&" in url and monkey["left"]:
            monkey["left"] = 0
            body = io.BytesIO()
            Image.new("RGB", (TILE, TILE)).save(body, format="PNG")
            response.content = body.getvalue()
        return response
    stub.get = get
    pano = Panorama("p")
    assert pano.panorama_image is None and pano.failure == "unavailable"


def test_the_download_stops_at_its_time_budget(google, monkeypatch):
    monkeypatch.setattr(pano_module, "DOWNLOAD_BUDGET", -1)
    stub = google(whole_pano(8192))
    assert Panorama("p").failure == "unavailable" and stub.calls == 0


def test_the_slowest_download_ends_before_gunicorn_kills_the_worker():
    """At 120 s. The last tile starts within the budget, and the session tries it twice."""
    assert pano_module.DOWNLOAD_BUDGET + 2 * sum(pano_module.TILE_TIMEOUT) < 120
