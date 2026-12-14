import base64
import io
import json
import re
import urllib.error

import pytest
from conftest import FakeGemini, white

from vehicle_profiling.masking import MaskingError, to_jpeg
from vehicle_profiling.vlm import (CROP_PROMPT, REAR_PHOTO_PROMPT, BackendError, GeminiBackend, Identification,
                                   LocalBackend, combine, parse_reply)


# ------------------------------------------------------------------------------------------------------ cloud model
@pytest.mark.parametrize("picture", [white(), to_jpeg(white()), "picture.jpg", None])
def test_the_cloud_backend_refuses_everything_that_the_masker_did_not_make(make_masker, picture):
    client = FakeGemini()
    with pytest.raises(MaskingError):
        GeminiBackend(make_masker(), "model", client).identify(picture, CROP_PROMPT)
    assert client.requests == []


def test_the_cloud_backend_refuses_an_object_that_only_looks_like_a_masked_image(make_masker):
    class LooksAlike:
        jpeg = to_jpeg(white())

    client = FakeGemini()
    with pytest.raises(MaskingError):
        GeminiBackend(make_masker(), "model", client).identify(LooksAlike(), CROP_PROMPT)
    assert client.requests == []


def test_the_cloud_backend_needs_a_masker():
    with pytest.raises(MaskingError):
        GeminiBackend(None, "model", FakeGemini())


def test_the_cloud_backend_sends_the_masked_picture_and_the_prompt(make_masker):
    pytest.importorskip("google.genai")
    client, masker = FakeGemini(), make_masker()
    masked = masker.mask(white())
    answer = GeminiBackend(masker, "model", client).identify(masked, REAR_PHOTO_PROMPT)
    assert answer == Identification("Honda", "CR-V", "2017-2022", "SUV", "Blue")
    picture, text = client.requests[0]["contents"]
    assert picture.inline_data.data == masked.jpeg and text == REAR_PHOTO_PROMPT.text
    assert client.requests[0]["config"].temperature == 0.1
    assert client.requests[0]["config"].tools is None


def test_the_key_comes_from_the_environment_only(make_masker, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(BackendError, match="GEMINI_API_KEY"):
        GeminiBackend(make_masker(), "model")


# ---------------------------------------------------------------------------------------------------------- prompts
def test_no_prompt_asks_for_the_plate():
    keys = re.findall(r"^- (\w+) \(", REAR_PHOTO_PROMPT.text, re.M)
    assert keys == ["make", "model", "year_range", "body_type", "visual_cues"]
    assert re.findall(r"^(\w+): \[", CROP_PROMPT.text, re.M) == ["Make", "Model", "Year", "Color", "Type"]
    for prompt in (CROP_PROMPT, REAR_PHOTO_PROMPT):
        assert not re.search(r"license_plate|plate (number|text)|registration", prompt.text, re.I)


# ---------------------------------------------------------------------------------------------------------- replies
def test_reply_in_lines():
    answer = parse_reply("**Make:** Ford\nModel: Bronco Sport\nYear: 2021-present\nColor: Unknown\nType: SUV")
    assert answer == Identification("Ford", "Bronco Sport", "2021-present", "SUV", None)


def test_reply_in_json():
    reply = {"make": "Toyota", "model": "RAV4", "year_range": "2019-2022", "body_type": "SUV",
             "visual_cues": "Blue hybrid badge on the tailgate"}
    answer = parse_reply("```json\n" + json.dumps(reply) + "\n```")
    assert answer == Identification("Toyota", "RAV4", "2019-2022", "SUV", badge="hybrid")


@pytest.mark.parametrize("cues, badge", [("TDI badge", "diesel"), ("no hybrid badge is visible", None), ("", None)])
def test_badges(cues, badge):
    assert parse_reply(json.dumps({"make": "A", "model": "B", "visual_cues": cues})).badge == badge


def test_other_fields_of_a_reply_are_dropped():
    answer = parse_reply(json.dumps({"make": "Kia", "model": "Soul", "license_plate": "should not be kept"}))
    assert "should not be kept" not in repr(answer)


@pytest.mark.parametrize("reply", ["", "I cannot help with that.", "Make: Unknown\nModel: N/A", "[1, 2]", None])
def test_reply_without_an_answer(reply):
    assert not parse_reply(reply).named


def test_vote_over_several_pictures():
    honda, ford = Identification("Honda", "CR-V", "2017-2022"), Identification("Ford", "Escape", "2017-2019")
    assert combine([(ford, 0.05), (honda, 0.04), (honda, 0.03)]) == honda
    assert combine([(Identification(), 0.5), (ford, 0.03)]) == ford
    # The make and the model of the result always come from the same answer.
    pilot = Identification("Honda", "Pilot", "2016-2022")
    assert combine([(ford, 0.05), (honda, 0.04), (pilot, 0.03)]) == honda
    assert combine([]) == Identification()


# ------------------------------------------------------------------------------------------------------ local model
@pytest.mark.parametrize("url", ["http://example.com/v1", "http://192.168.0.5:11434/v1",
                                 "https://localhost.example.com"])
def test_the_local_backend_accepts_only_this_computer(url):
    with pytest.raises(ValueError):
        LocalBackend(url, "gemma3:27b")


def test_the_local_backend_refuses_cloud_models_of_a_local_server():
    with pytest.raises(ValueError):
        LocalBackend("http://localhost:11434/v1", "some-model:cloud")


def test_the_local_backend_accepts_an_unmasked_picture():
    backend, requests = LocalBackend("http://localhost:11434/v1", "gemma3:27b"), []

    class Server:
        @staticmethod
        def open(request, timeout):
            requests.append(json.loads(request.data))
            return io.BytesIO(b'{"choices": [{"message": {"content": "Make: Mazda\\nModel: CX-5"}}]}')

    backend._opener = Server
    assert backend.identify(white(), CROP_PROMPT) == Identification("Mazda", "CX-5")
    picture, text = requests[0]["messages"][0]["content"]
    assert text["text"] == CROP_PROMPT.text
    assert base64.b64decode(picture["image_url"]["url"].split(",")[1]) == to_jpeg(white())


def test_a_local_server_that_does_not_run():
    backend = LocalBackend("http://localhost:11434/v1", "gemma3:27b")

    class NoServer:
        @staticmethod
        def open(request, timeout):
            raise urllib.error.URLError("connection refused")

    backend._opener = NoServer
    with pytest.raises(BackendError):
        backend.identify(white(), CROP_PROMPT)
