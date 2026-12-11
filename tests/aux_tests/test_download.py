from io import BytesIO
from unittest.mock import patch
from urllib.error import URLError

import pytest

from TTS.utils.download import download_url


class Response(BytesIO):
    def __init__(self, body, status, headers):
        super().__init__(body)
        self.status = status
        self.headers = headers

    def info(self):
        return self.headers


@pytest.mark.parametrize("supports_range", [True, False])
def test_resume_respects_range_response(tmp_path, supports_range):
    payload = b"audio dataset"
    target = tmp_path / "data.wav"
    target.write_bytes(payload[:3])

    def urlopen(request):
        if request.get_method() == "HEAD":
            return Response(b"", 200, {"Content-Length": str(len(payload))})
        assert request.get_header("Range") == "bytes=3-"
        if supports_range:
            return Response(payload[3:], 206, {"Content-Range": "bytes 3-12/13"})
        return Response(payload, 200, {})

    with patch("urllib.request.urlopen", side_effect=urlopen):
        if supports_range:
            download_url("https://example.org/data.wav", str(tmp_path), "data.wav", resume=True, progress_bar=False)
            assert target.read_bytes() == payload
        else:
            with pytest.raises(URLError, match="resume"):
                download_url("https://example.org/data.wav", str(tmp_path), "data.wav", resume=True, progress_bar=False)
            assert target.read_bytes() == payload[:3]
