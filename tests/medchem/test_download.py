"""Tiny local responses exercise the EBI downloader without network access."""

from __future__ import annotations

import hashlib
import io
import re
import tarfile
from importlib import import_module
from urllib.error import HTTPError

import pytest

pytest.importorskip("rdkit")
prep = import_module("rsi.medchem.prepare")


class Response(io.BytesIO):
    def __init__(self, body, span=None, *, status=206, length=None):
        super().__init__(body)
        self.status = status
        self.headers = {"Content-Length": str(len(body) if length is None else length)}
        if span is not None:
            self.headers["Content-Range"] = span


@pytest.fixture
def archive(monkeypatch):
    database = b"fixture data"
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        entry = tarfile.TarInfo(prep.SQLITE)
        entry.size = len(database)
        tar.addfile(entry, io.BytesIO(database))
    data = buf.getvalue()
    monkeypatch.setattr(prep, "ARCHIVE_BYTES", len(data))
    monkeypatch.setattr(prep, "SQLITE_BYTES", len(database))
    monkeypatch.setattr(prep, "CHECKSUM", hashlib.sha256(data).hexdigest())
    monkeypatch.setattr(prep, "RANGE_BYTES", 31)
    monkeypatch.setattr(prep, "MIN_PROGRESS_BYTES", 4)
    monkeypatch.setattr(prep.time, "sleep", lambda _: None)
    monkeypatch.setattr(
        prep.urllib.request,
        "urlopen",
        lambda *_a, **_kw: pytest.fail("unexpected HTTP request"),
    )
    return data


def bounds(request):
    assert request.get_header("Accept-encoding") == "identity"
    return tuple(
        map(
            int,
            re.fullmatch(r"bytes=(\d+)-(\d+)", request.get_header("Range")).groups(),
        )
    )


def test_interrupt_retry_and_atomic_promotion(monkeypatch, tmp_path, archive):
    requests = []
    dest = tmp_path / prep.ARCHIVE
    part = dest.with_suffix(".part")
    part.write_bytes(archive[:11])

    def serve(req, timeout):
        assert not dest.exists()
        first, last = bounds(req)
        requests.append(first)
        if len(requests) == 1:
            raise HTTPError(prep.URL, 503, "retry later", {}, None)
        if len(requests) == 2:
            # Connection closed without an exception before the declared end.
            data = archive[first : first + 8]
        else:
            last = min(last, first + 15)  # shorter but valid server-selected range
            data = archive[first : last + 1]
        return Response(
            data, f"bytes {first}-{last}/{len(archive)}", length=last - first + 1
        )

    monkeypatch.setattr(prep.urllib.request, "urlopen", serve)
    assert prep.database(tmp_path).read_bytes() == b"fixture data"
    assert requests[:3] == [11, 11, 19]
    assert dest.read_bytes() == archive and not part.exists()
    assert prep.database(tmp_path).read_bytes() == b"fixture data"


@pytest.mark.parametrize("reset", [False, True])
def test_repeated_partial_ranges_reach_verified_archive(
    monkeypatch, tmp_path, archive, reset
):
    starts = []

    class Interrupted(Response):
        def read1(self, size):
            if reset and self.tell():
                raise ConnectionResetError
            return super().read1(size)

    def serve(req, timeout):
        first, last = bounds(req)
        starts.append(first)
        return Interrupted(
            archive[first : first + 8],
            f"bytes {first}-{last}/{len(archive)}",
            length=last - first + 1,
        )

    monkeypatch.setattr(prep.urllib.request, "urlopen", serve)
    monkeypatch.setattr(prep.time, "sleep", lambda _: pytest.fail("unexpected backoff"))
    assert prep.database(tmp_path).read_bytes() == b"fixture data"
    assert starts == list(range(0, len(archive), 8))
    assert len(starts) > prep.MAX_RETRIES + 1
    assert (tmp_path / prep.ARCHIVE).read_bytes() == archive


@pytest.mark.parametrize("size,declared", [(0, 31), (1, 31), (1, 1)])
def test_stalled_or_tiny_ranges_hit_retry_limit(
    monkeypatch, tmp_path, archive, size, declared
):
    starts = []

    def serve(req, timeout):
        first, _ = bounds(req)
        starts.append(first)
        return Response(
            archive[first : first + size],
            f"bytes {first}-{first + declared - 1}/{len(archive)}",
            length=declared,
        )

    monkeypatch.setattr(prep.urllib.request, "urlopen", serve)
    with pytest.raises(ConnectionError, match="rerun to resume"):
        prep.database(tmp_path)
    assert starts == [i * size for i in range(prep.MAX_RETRIES + 1)]
    dest = tmp_path / prep.ARCHIVE
    assert not dest.exists()
    assert dest.with_suffix(".part").read_bytes() == archive[: size * len(starts)]


def test_permanent_http_error_after_partial_range_is_not_retried(
    monkeypatch, tmp_path, archive
):
    def serve(req, timeout):
        first, last = bounds(req)
        if first:
            raise HTTPError(prep.URL, 403, "forbidden", {}, None)
        return Response(archive[:8], f"bytes 0-{last}/{len(archive)}", length=last + 1)

    monkeypatch.setattr(prep.urllib.request, "urlopen", serve)
    with pytest.raises(HTTPError, match="403"):
        prep.database(tmp_path)
    assert (tmp_path / prep.ARCHIVE).with_suffix(".part").read_bytes() == archive[:8]


@pytest.mark.parametrize(
    "case", ["start", "end", "size", "missing", "length", "ignored", "encoding"]
)
def test_unexpected_range_does_not_change_the_partial_file(
    monkeypatch, tmp_path, archive, case
):
    dest = tmp_path / prep.ARCHIVE
    part = dest.with_suffix(".part")
    part.write_bytes(archive[:8])

    def bad(req, timeout):
        first, last = bounds(req)
        if case == "ignored":
            return Response(archive, status=200)
        first += int(case == "start")
        last += int(case == "end")
        total = len(archive) + int(case == "size")
        span = None if case == "missing" else f"bytes {first}-{last}/{total}"
        response = Response(
            archive[first : last + 1], span, length=1 if case == "length" else None
        )
        if case == "encoding":
            response.headers["Content-Encoding"] = "gzip"
        return response

    monkeypatch.setattr(prep.urllib.request, "urlopen", bad)
    with pytest.raises(ValueError, match="ChEMBL"):
        prep.database(tmp_path)
    assert part.read_bytes() == archive[:8] and not dest.exists()


def test_persistent_errors_leave_progress_for_the_next_run(
    monkeypatch, tmp_path, archive
):
    dest = tmp_path / prep.ARCHIVE
    starts = []

    def offline(req, timeout):
        first, last = bounds(req)
        starts.append(first)
        if first:
            raise TimeoutError
        return Response(archive[: last + 1], f"bytes 0-{last}/{len(archive)}")

    monkeypatch.setattr(prep.urllib.request, "urlopen", offline)
    with pytest.raises(ConnectionError, match="rerun to resume"):
        prep.database(tmp_path)
    assert starts == [0] + [31] * (prep.MAX_RETRIES + 1)
    assert dest.with_suffix(".part").read_bytes() == archive[:31] and not dest.exists()


def test_completed_part_needs_no_new_request(tmp_path, archive):
    (tmp_path / prep.ARCHIVE).with_suffix(".part").write_bytes(archive)
    assert prep.database(tmp_path).read_bytes() == b"fixture data"


def test_chunked_response_cannot_exceed_its_range(monkeypatch, tmp_path, archive):
    part = (tmp_path / prep.ARCHIVE).with_suffix(".part")
    part.write_bytes(archive[:3])
    response = Response(archive[3:16], f"bytes 3-14/{len(archive)}")
    del response.headers["Content-Length"]
    monkeypatch.setattr(
        prep.urllib.request, "urlopen", lambda *args, **kwargs: response
    )
    with pytest.raises(ValueError, match="overlong"):
        prep.database(tmp_path)
    assert part.read_bytes() == archive[:3]


def test_wrong_digest_never_extracted_and_next_attempt_restarts(
    monkeypatch, tmp_path, archive
):
    dest = tmp_path / prep.ARCHIVE
    responses = iter((b"!" * len(archive), archive))

    def full(req, timeout):
        assert bounds(req)[0] == 0
        return Response(next(responses), status=200)

    monkeypatch.setattr(prep.urllib.request, "urlopen", full)
    with pytest.raises(ValueError, match="SHA-256"):
        prep.database(tmp_path)
    assert not dest.exists() and not (tmp_path / "chembl_37.db").exists()
    assert prep.database(tmp_path).read_bytes() == b"fixture data"
