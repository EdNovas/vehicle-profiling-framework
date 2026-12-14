"""Make, model and model-year range from a Vision Language Model (Section 2.7; prompts and settings in the supplement).

Two backends are available:
    GeminiBackend  a cloud model. The pictures leave this computer, so it accepts only MaskedImage objects, which only
                   masking.Masker can make. There is no setting that turns this off.
    LocalBackend   a model on this computer behind an OpenAI-compatible server, for example Ollama or LM Studio.

Only the fields listed in FIELDS are kept from a reply. All other text of the reply is dropped.
"""
import base64
import ipaddress
import json
import os
import re
import time
import urllib.error
import urllib.request
from collections import defaultdict
from dataclasses import dataclass
from typing import NamedTuple
from urllib.parse import urlsplit

from .masking import MaskedImage, Masker, MaskingError, shrink, to_jpeg

TEMPERATURE = 0.1
RETRY_AFTER_SECONDS = (5, 20, 60)
TEMPORARY_ERRORS = (408, 429, 500, 502, 503, 504)


class Prompt(NamedTuple):
    text: str
    system: str | None = None
    json_reply: bool = False


# For crops from videos and for front views.
CROP_PROMPT = Prompt("""\
You are a vehicle identification expert. Look at this vehicle image carefully.
Identify the vehicle and respond with ONLY the following format, nothing else:
Make: [manufacturer name]
Model: [model name]
Year: [approximate year or year range, e.g. 2020-2023]
Color: [primary color]
Type: [sedan/SUV/pickup truck/van/bus/truck/motorcycle/other]

If you cannot determine a field with reasonable confidence, write 'Unknown'.""")

# For whole photos of the rear of a vehicle.
REAR_PHOTO_PROMPT = Prompt("""\
Identify the vehicle in this image. The photo is taken from behind by a roadside camera as a vehicle passes.
More than one vehicle can be in the frame: vehicles in the background or in other lanes, and part of the
vehicle ahead or behind. Identify ONLY the main vehicle: the largest vehicle in the frame whose rear
(licence plate area) is shown. Ignore smaller background vehicles and vehicles cut off by the edge of the frame.
Output a valid JSON object with exactly these keys:
- make (string, manufacturer name)
- model (string, specific model name)
- year_range (string, estimated production years based on visual generation features, e.g. "2018-2022")
- body_type (string, e.g. "Sedan", "SUV", "Pickup", "Hatchback", "Coupe", "Wagon")
- visual_cues (string, the key styling features that led to your identification)""",
                           system="Act as a professional car appraiser with 20 years of experience identifying "
                                  "vehicles by their exterior design cues, body lines, and generational styling "
                                  "changes.",
                           json_reply=True)


# -------------------------------------------------------------------------------------------------------- replies
FIELDS = {"make": "make", "model": "model", "year": "years", "year_range": "years", "color": "color",
          "type": "body_type", "body_type": "body_type"}
_UNKNOWN = re.compile(r"^(n/?a|none|null|other|-+|\?+)$|\bunknown\b|unidentifi|undetermin|unreadable|no vehicle"
                      r"|not (identifi|visible|applicable|determin)|cannot (be )?(determine|identif)", re.I)
# Badges that show the powertrain, unless the reply says that there is none ('no hybrid badge').
_BADGES = {"hybrid": r"hybrid|synergy drive",
           "diesel": r"\b(?:tdi|diesel|bluetec|duramax|cummins|power ?stroke|ecodiesel|crdi|tdci)\b"}
_DENIED = r"\b(?:no|not|non|without|lacks?|absence of)\b[^.,;]{0,25}(?:%s)"


@dataclass(frozen=True)
class Identification:
    """Answer of the VLM for one vehicle. A field is None if the model did not know it."""
    make: str | None = None
    model: str | None = None
    years: str | None = None
    body_type: str | None = None
    color: str | None = None
    badge: str | None = None        # "hybrid" or "diesel" if a badge shows it

    @property
    def named(self):
        return bool(self.make and self.model)


def parse_reply(text):
    """Identification from a reply in JSON or in lines such as 'Make: Honda'."""
    values = _json_values(text or "") or _line_values(text or "")
    found = {}
    for key, value in values.items():
        field = FIELDS.get(str(key).strip().lower().replace(" ", "_"))
        value = "" if value is None else str(value).strip()
        if field and value and not _UNKNOWN.search(value):
            found.setdefault(field, value)
    cues = str(values.get("visual_cues") or "")
    badge = next((name for name, words in _BADGES.items()
                  if re.search(words, cues, re.I) and not re.search(_DENIED % words, cues, re.I)), None)
    return Identification(**found, badge=badge)


def _json_values(text):
    try:
        values = json.loads(text[text.index("{"):text.rindex("}") + 1])
    except ValueError:
        return {}
    return values if isinstance(values, dict) else {}


def _line_values(text):
    lines = (line.replace("*", "").split(":", 1) for line in text.splitlines() if ":" in line)
    return {key.strip(" -"): value for key, value in lines}


def combine(answers):
    """One Identification from [(Identification, weight)] for several pictures of the same vehicle.

    The pictures vote, and the weight of a picture is the share of the frame that the vehicle covers. The make is
    decided first. The model is then chosen among the answers with this make, and the other fields among the answers
    with this make and model, so that the result never mixes two vehicles.
    """
    fields = {}
    for field in ("make", "model", "years", "body_type", "color"):
        votes, spelling = defaultdict(float), {}
        for answer, weight in answers:
            value = getattr(answer, field)
            if value:
                votes[value.casefold()] += weight
                spelling.setdefault(value.casefold(), value)
        winner = max(votes, key=votes.get) if votes else None
        fields[field] = spelling.get(winner)
        if winner and field in ("make", "model"):
            answers = [(a, weight) for a, weight in answers if (getattr(a, field) or "").casefold() == winner]
    return Identification(**fields, badge=next((answer.badge for answer, _ in answers if answer.badge), None))


# ------------------------------------------------------------------------------------------------------- backends
class BackendError(RuntimeError):
    """The model gave no answer."""


class GeminiBackend:
    """Gemini API. The key is read from the environment variable GEMINI_API_KEY and from nowhere else."""

    def __init__(self, masker, model, client=None):
        if not isinstance(masker, Masker):
            raise MaskingError("a cloud model can only be used together with a Masker whose models are loaded")
        self.model = model
        self._client = client or self._connect()

    @staticmethod
    def _connect():
        key = os.environ.get("GEMINI_API_KEY")
        if not key:
            raise BackendError("the environment variable GEMINI_API_KEY is not set")
        from google import genai
        return genai.Client(api_key=key, http_options=genai.types.HttpOptions(timeout=120_000))

    def identify(self, image, prompt):
        """Send one masked picture and the prompt. Anything that is not a MaskedImage is refused."""
        if type(image) is not MaskedImage:
            raise MaskingError("only pictures from Masker.mask may be sent to a cloud model")
        from google.genai import types
        picture = types.Part.from_bytes(data=image.jpeg, mime_type="image/jpeg")
        config = types.GenerateContentConfig(temperature=TEMPERATURE, system_instruction=prompt.system,
                                             response_mime_type="application/json" if prompt.json_reply else None)
        return parse_reply(self._request(contents=[picture, prompt.text], config=config).text)

    def _request(self, **request):
        import httpx
        from google.genai import errors
        for wait in (*RETRY_AFTER_SECONDS, None):
            try:
                return self._client.models.generate_content(model=self.model, **request)
            except (errors.APIError, httpx.TransportError) as error:
                if wait is None or getattr(error, "code", 503) not in TEMPORARY_ERRORS:
                    message = str(getattr(error, "message", None) or error)
                    raise BackendError("Gemini: " + _without_key(message)) from None
            time.sleep(wait)


def _without_key(message):
    key = os.environ.get("GEMINI_API_KEY")
    return message.replace(key, "(key)") if key else message


class LocalBackend:
    """A model on this computer behind an OpenAI-compatible server. Its pictures do not have to be masked."""

    def __init__(self, url, model):
        if not _is_this_computer(url):
            raise ValueError(f"the local backend needs a server on this computer (localhost), not {url}")
        if "cloud" in model.lower():
            raise ValueError(f"{model} looks like a cloud model. A local server such as Ollama would send the pictures "
                             "on to the internet")
        self.model = model
        self._url = url.rstrip("/") + "/chat/completions"
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))       # never through a proxy

    def identify(self, image, prompt):
        jpeg = image.jpeg if isinstance(image, MaskedImage) else to_jpeg(shrink(image)[0])
        picture = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")
        messages = [{"role": "system", "content": prompt.system}] if prompt.system else []
        messages.append({"role": "user", "content": [{"type": "image_url", "image_url": {"url": picture}},
                                                     {"type": "text", "text": prompt.text}]})
        body = json.dumps({"model": self.model, "temperature": TEMPERATURE, "messages": messages}).encode("utf-8")
        request = urllib.request.Request(self._url, data=body, headers={"Content-Type": "application/json"})
        try:
            with self._opener.open(request, timeout=600) as response:
                reply = json.load(response)
            return parse_reply(reply["choices"][0]["message"]["content"])
        except (urllib.error.URLError, TimeoutError, ValueError, LookupError, TypeError) as error:
            raise BackendError(f"local model server at {self._url}: {error}") from None


def _is_this_computer(url):
    host = urlsplit(url).hostname or ""
    try:
        return host == "localhost" or ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False
