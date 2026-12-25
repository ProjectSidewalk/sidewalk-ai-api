"""What is asked of Google's tile server, and how patiently, and how the end of a store file is found. test_panorama.py
covers what is made of the answers and the files."""
import io
import socket
import types
from urllib.parse import parse_qs, urlsplit

import cv2
import numpy as np
import pytest
import requests
from PIL import Image

from sidewalk_ai_api import panorama as pano_module
from sidewalk_ai_api.panorama import Panorama, TileRefused, TileUnavailable


def answer(tile, status=200, form="PNG"):
    body = io.BytesIO()
    Image.fromarray(tile).save(body, format=form)
    return types.SimpleNamespace(status_code=status, content=body.getvalue())


TILE = np.random.default_rng(0).integers(0, 256, (512, 512, 3), dtype=np.uint8)
BLACK = np.zeros_like(TILE)


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """No test here reaches the network, whatever the code asks with. The code catches the error and tries again, so an
    attempt is also reported at the end."""
    tried = []

    def refuse(*args, **kwargs):
        tried.append(args)
        raise AssertionError(f"a test tried to reach the network: {args}")
    monkeypatch.setattr(requests.Session, "request", refuse)
    for owner, name in [(socket, "getaddrinfo"), (socket.socket, "connect"), (socket.socket, "connect_ex")]:
        monkeypatch.setattr(owner, name, refuse)
    yield
    assert tried == []


@pytest.fixture
def google(monkeypatch):
    """google.install(*answers, seconds=0) serves them in turn, the last one for good, and returns a Panorama to ask for
    tiles. ``google.asked`` has every request's (url, options), ``google.waits`` every pause. The clock moves only by
    those pauses, and by ``seconds`` a request."""
    clock = types.SimpleNamespace(now=1000.0)
    google = types.SimpleNamespace(asked=[], waits=[], clock=clock)

    def sleep(seconds):
        google.waits.append(seconds)
        clock.now += seconds
    monkeypatch.setattr(pano_module, "time", types.SimpleNamespace(
        sleep=sleep, monotonic=lambda: clock.now, perf_counter=lambda: clock.now))

    def install(*answers, seconds=0):
        answers = list(answers)
        google.asked.clear()
        google.waits.clear()

        def get(url, **options):
            google.asked.append((url, options))
            clock.now += seconds
            this = answers.pop(0) if len(answers) > 1 else answers[0]
            if isinstance(this, Exception):
                raise this
            return this
        monkeypatch.setattr(pano_module, "SESSION", types.SimpleNamespace(get=get))
        pano = Panorama.__new__(Panorama)
        pano.pano_id, pano.deadline = "-8b5AFOGwbpCBubGUgkMvA", clock.now + pano_module.DOWNLOAD_BUDGET
        return pano
    google.install = install
    return google


def test_a_tile_request_names_this_panorama_and_this_tile(google):
    """Another id, or x and y swapped, would be a vote on another picture."""
    pano = google.install(answer(TILE))
    assert np.array_equal(pano._fetch_tile(7, 3, 4), TILE)
    ((url, options),) = google.asked
    parts = urlsplit(url)
    assert (parts.scheme, parts.netloc, parts.path) == ("https", "streetviewpixels-pa.googleapis.com", "/v1/tile")
    assert parse_qs(parts.query) == {"cb_client": ["maps_sv.tactile"], "panoid": ["-8b5AFOGwbpCBubGUgkMvA"],
                                     "x": ["7"], "y": ["3"], "zoom": ["4"]}
    assert options == {"headers": pano_module.HEADERS, "timeout": (5, 10)}   # without one, a dead connection hangs
    assert options["headers"]["User-Agent"].startswith("Mozilla/5.0")


def test_only_an_all_black_tile_is_past_the_edge(google):
    almost = BLACK.copy()
    almost[511, 511, 2] = 1
    pano = google.install(answer(BLACK), answer(almost))
    assert pano._fetch_tile(0, 0, 4) is None and len(google.asked) == 1
    assert np.array_equal(pano._fetch_tile(0, 0, 4), almost)


@pytest.mark.parametrize("bad", [
    types.SimpleNamespace(status_code=500, content=b""), types.SimpleNamespace(status_code=429, content=b""),
    answer(TILE, status=206), types.SimpleNamespace(status_code=200, content=b"<html>sorry</html>"),
    types.SimpleNamespace(status_code=200, content=answer(TILE).content[:9000]), answer(TILE[:256]), answer(TILE[:, :511]),
    requests.ConnectionError("reset")], ids=["500", "429", "206", "html", "half a tile", "too low", "too narrow", "reset"])
def test_three_tries_with_a_longer_pause_before_each(google, bad):
    pano = google.install(bad)
    with pytest.raises(TileUnavailable, match="tile x=1 y=2 zoom=4: ") as error:
        pano._fetch_tile(1, 2, 4)
    assert not isinstance(error.value, TileRefused)
    assert len(google.asked) == 3 and google.waits == [0.5, 1.0]
    pano = google.install(bad, bad, answer(TILE))
    assert np.array_equal(pano._fetch_tile(1, 2, 4), TILE)
    pano = google.install(bad, answer(BLACK))
    assert pano._fetch_tile(1, 2, 4) is None


@pytest.mark.parametrize("status", [400, 404])
def test_a_refused_tile_is_not_asked_again(google, status):
    pano = google.install(types.SimpleNamespace(status_code=status, content=b""))
    with pytest.raises(TileRefused):
        pano._fetch_tile(5, 2, 4)
    assert len(google.asked) == 1 and google.waits == []


def test_no_try_starts_after_the_time_budget(google):
    """gunicorn kills the worker at 120 s, and every model loads again. A slow answer uses up 15 s."""
    pano = google.install(requests.ReadTimeout("read timed out"), seconds=15)
    pano.deadline = google.clock.now + 20
    with pytest.raises(TileUnavailable, match="out of time .*read timed out"):
        pano._fetch_tile(1, 2, 4)
    assert len(google.asked) == 2                    # at 0 s and 15.5 s; the third would start at 31.5 s
    with pytest.raises(TileUnavailable, match="out of time .not asked"):
        pano._fetch_tile(1, 3, 4)
    assert len(google.asked) == 2


def test_the_time_budget_covers_the_whole_download(google):
    """Every tile in time, but slowly: the walk along the row alone is 11 tiles."""
    google.install(answer(TILE), seconds=6)
    pano = Panorama("p")
    assert pano.panorama_image is None and pano.failure == "unavailable"
    assert len(google.asked) == 8                    # at 0, 6, ... 42 s: none after 45 s


def test_a_refusal_after_the_first_tile_is_not_a_missing_panorama(google):
    """Google knew the panorama a moment ago, so the label is tried again another night."""
    google.install(answer(TILE), types.SimpleNamespace(status_code=404, content=b""))
    assert Panorama("p").failure == "unavailable" and len(google.asked) == 2


def test_the_session_is_the_same_for_every_tile_and_keeps_no_cookies(google, monkeypatch):
    """A session per tile would open a connection per tile, which took twice as long. ``google`` only stops the
    clock here: the session is the real one."""
    sessions, tile = [], answer(TILE)
    monkeypatch.setattr(requests.Session, "request", lambda self, *a, **k: sessions.append(self) or tile)
    Panorama("p")
    assert len(sessions) == 11 + 16 * 8 and all(session is pano_module.SESSION for session in sessions)
    adapter = pano_module.SESSION.get_adapter("https://streetviewpixels-pa.googleapis.com/")
    assert adapter.max_retries.total == 1            # what the 120 s sum in test_panorama.py counts on
    assert pano_module.SESSION.cookies.get_policy().allowed_domains() == ()


def test_the_colours_are_opencvs(google, monkeypatch):
    """Google's tiles are RGB, a file read by OpenCV is BGR, and the models are fed as if everything were BGR."""
    red = np.zeros((4096, 8192, 3), dtype=np.uint8) + np.array([200, 100, 50], dtype=np.uint8)
    red += (np.sin(np.arange(8192) * 2 * np.pi / 8192 * 40) * 20).astype(np.int8).astype(np.uint8)[None, :, None]
    monkeypatch.setattr(Panorama, "_tile_columns", lambda self, zoom: 16)
    monkeypatch.setattr(Panorama, "_fetch_tile", lambda self, x, y, zoom: red[y * 512:(y + 1) * 512, x * 512:(x + 1) * 512])
    image = Panorama("p").panorama_image
    assert np.array_equal(image, cv2.cvtColor(red, cv2.COLOR_RGB2BGR)) and image[0, 0].tolist() == [50, 100, 200]


def test_the_end_of_a_jpeg_is_looked_for_after_its_whole_header():
    """Every segment of the header is stepped over by its length, whatever bytes are in it."""
    end = b"\xff\xd9"
    header = b"\xff\xd8" + b"\xff\xe0\x00\x04\xff\xda" + b"\xff\xe1\x01\x04" + end * 129 + b"\xff\xdb\x00\x05" + end + b"\x00"
    picture = b"\xff\xda\x00\x04\x01\x02" + b"\xff\x00\x20\x00 picture"   # its data can look like one more segment
    assert not pano_module.jpeg_is_whole(header + picture)
    assert pano_module.jpeg_is_whole(header + picture + end) and pano_module.jpeg_is_whole(header + picture + end + b"more")
