import os
import signal
import socket
import subprocess
import time
import wave

import pytest
import requests

from TTS.utils.import_utils import is_torch_greater_or_equal

PORT = 5003


def wait_for_server(host, port, timeout=30):
    start_time = time.time()
    while time.time() - start_time < timeout:
        try:
            with socket.create_connection((host, port), timeout=2):
                return True
        except (OSError, ConnectionRefusedError):
            time.sleep(1)
    raise TimeoutError(f"Server at {host}:{port} did not start within {timeout} seconds.")


@pytest.fixture(scope="module", autouse=True)
def start_flask_server():
    server_process = subprocess.Popen(
        ["python", "-m", "TTS.server.server", "--port", str(PORT)],
    )
    wait_for_server("localhost", PORT)
    yield
    os.kill(server_process.pid, signal.SIGTERM)
    server_process.wait()


def test_flask_server(tmp_path):
    url = f"http://localhost:{PORT}/api/tts?text=synthesis%20schmynthesis"
    response = requests.get(url)
    assert response.status_code == 200, f"Request failed with status code {response.status_code}"

    wav_path = tmp_path / "output.wav"
    with wav_path.open("wb") as f:
        f.write(response.content)

    with wave.open(str(wav_path), "rb") as wav_file:
        num_frames = wav_file.getnframes()
        assert num_frames > 0, "WAV file contains no frames."


@pytest.mark.parametrize("response_format", ["wav", "mp3", "opus", "aac", "flac", "pcm", None])
def test_openai_speech(response_format):
    if response_format == "aac" and not is_torch_greater_or_equal("2.9"):
        import torchaudio

        if "ffmpeg" not in torchaudio.list_audio_backends():
            pytest.skip("torchaudio's soundfile backend cannot write AAC")
    payload = {"input": "synthesis schmynthesis"}
    if response_format is not None:
        payload["response_format"] = response_format
    response = requests.post(f"http://localhost:{PORT}/v1/audio/speech", json=payload)
    assert response.status_code == 200, f"Request failed with status code {response.status_code}"

    audio = response.content
    # the OpenAI API defaults to mp3
    response_format = response_format or "mp3"
    if response_format == "wav":
        assert audio.startswith(b"RIFF")
    elif response_format == "mp3":
        assert audio.startswith(b"ID3") or (audio[0] == 0xFF and audio[1] & 0xE0 == 0xE0)
    elif response_format == "opus":
        assert audio.startswith(b"OggS")
    elif response_format == "aac":
        assert audio[4:8] == b"ftyp"
    elif response_format == "flac":
        assert audio.startswith(b"fLaC")
    else:
        assert len(audio) > 0 and len(audio) % 2 == 0
