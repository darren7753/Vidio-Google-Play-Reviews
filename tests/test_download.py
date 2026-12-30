"""Downloading the model: one bad download must not fail the night, but a changed file must."""

import hashlib
import io

import pytest

from vidio_reviews import label

GOOD = b"the whole model" * 1000
SHA = hashlib.sha256(GOOD).hexdigest()
URL = "https://example.com/model.gguf"


class Response(io.BytesIO):
    headers = {"Content-Length": str(len(GOOD))}


@pytest.fixture
def replies(monkeypatch, tmp_path):
    """Play back downloads, without waiting between them. The last one repeats."""
    monkeypatch.setattr(label, "CACHE", tmp_path)
    monkeypatch.setattr(label.time, "sleep", lambda seconds: None)
    calls = []

    def play(*bodies):
        def urlopen(url, timeout):
            body = bodies[min(len(calls), len(bodies) - 1)]
            calls.append(url)
            if isinstance(body, Exception):
                raise body
            return Response(body)

        monkeypatch.setattr(label.urllib.request, "urlopen", urlopen)
        return calls

    return play


def test_a_cut_off_download_is_tried_again(replies, capsys):
    calls = replies(GOOD[:500], GOOD)
    assert label.download(URL, SHA).read_bytes() == GOOD
    assert len(calls) == 2
    assert "got 500 of 15,000 bytes" in capsys.readouterr().out


def test_a_lost_connection_is_tried_again(replies):
    calls = replies(ConnectionResetError("reset"), TimeoutError("timed out"), GOOD)
    assert label.download(URL, SHA).read_bytes() == GOOD
    assert len(calls) == 3


def test_a_changed_file_is_never_used(replies, tmp_path):
    calls = replies(b"another model")
    with pytest.raises(RuntimeError, match="has changed"):
        label.download(URL, SHA)
    assert len(calls) == label.DOWNLOAD_TRIES
    assert not list(tmp_path.iterdir())


def test_a_finished_download_is_reused(replies):
    calls = replies(GOOD)
    label.download(URL, SHA)
    label.download(URL, SHA)
    assert len(calls) == 1
