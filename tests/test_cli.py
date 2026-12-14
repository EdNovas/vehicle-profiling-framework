"""The command line from start to end, with fake detectors and a fake cloud client."""
import functools
import json

import numpy as np
import pandas as pd
import pytest
import yaml
from conftest import HEIGHT, WIDTH, FakeGemini, boxes_of, decode, plate, white
from PIL import Image

from vehicle_profiling import cli
from vehicle_profiling.config import load_config
from vehicle_profiling.vlm import BackendError, GeminiBackend, Identification

PLATE = (300, 300, 400, 340)


class FakeYolo:
    names = {0: "car", 1: "pickup_truck", 2: "pedestrian"}


@pytest.fixture
def cloud(monkeypatch):
    client = FakeGemini()
    monkeypatch.setattr(cli, "GeminiBackend", functools.partial(GeminiBackend, client=client))
    return client


@pytest.fixture
def run(tmp_path, model_files, detections, monkeypatch):
    """Runs the command line with a configuration file in tmp_path. Every picture shows one car with a plate."""
    (tmp_path / "factors.csv").write_text("vehicle_class,model_year,fuel,NOx\npassenger car,2019,gasoline,0.1\n"
                                          "passenger car,2020,gasoline,0.2\npassenger truck,2019,gasoline,0.3\n"
                                          "passenger truck,2020,gasoline,0.4\n")
    (tmp_path / "fleet.csv").write_text("vehicle_class,model_year,fuel,count\npassenger car,2019,gasoline,1\n"
                                        "passenger car,2020,gasoline,3\npassenger truck,2020,gasoline,1\n")
    (tmp_path / "config.yaml").write_text(yaml.safe_dump({
        "recording_year": 2026, "masking": model_files,
        "detection": {"traffic_expert": "traffic.pt", "street_expert": "street.pt"},
        "emissions": {"factors": "factors.csv", "fleet": "fleet.csv"}}))
    detections["plate_model"] = [plate(PLATE)]
    monkeypatch.setattr(cli, "load_yolo", lambda path: FakeYolo())
    monkeypatch.setattr(cli, "largest_vehicle", lambda model, image: ("car", (100.0, 100.0, 500.0, 400.0)))
    return lambda source, *options: cli.main([str(source), "--config", str(tmp_path / "config.yaml"),
                                              "--out", str(tmp_path / "out"), *options])


@pytest.fixture
def photos(tmp_path):
    """Two drawn pictures with a description and a position in their metadata."""
    folder = tmp_path / "photos"
    folder.mkdir()
    for name, shade in (("a.jpg", 200), ("b.jpg", 230)):
        exif = Image.Exif()
        exif[0x010E] = "a description"
        exif.get_ifd(0x8825).update({1: "N", 2: (10.0, 20.0, 30.0)})
        Image.fromarray(np.full_like(white(), shade)).save(folder / name, exif=exif)
        assert b"Exif" in (folder / name).read_bytes()
    return folder


# ----------------------------------------------------------------------------------------------- masking and sending
def test_mask_only_writes_the_pictures_and_stops(run, photos, cloud, tmp_path):
    assert run(photos, "--view", "rear", "--backend", "gemini", "--mask-only") == 0
    files = sorted((tmp_path / "out" / "masked").glob("*.jpg"))
    assert len(files) == 2 and cloud.requests == []
    assert not (tmp_path / "out" / "vehicles.csv").exists()
    for path in files:
        assert (decode(path.read_bytes())[310:330, 310:390] == 0).all()
        assert b"Exif" not in path.read_bytes() and len(Image.open(path).getexif()) == 0
    assert pd.read_csv(tmp_path / "out" / "masked" / "masking.csv")["plates_masked"].tolist() == [1, 1]


def test_only_reviewed_pictures_are_sent(run, photos, cloud, tmp_path):
    pytest.importorskip("google.genai")
    run(photos, "--view", "rear", "--mask-only")
    masked = tmp_path / "out" / "masked"
    (masked / "1_1.jpg").unlink()                                    # the person does not want this picture to be sent
    assert run(photos, "--view", "rear", "--backend", "gemini", "--reviewed") == 0
    assert [r["contents"][0].inline_data.data for r in cloud.requests] == [(masked / "2_1.jpg").read_bytes()]
    notes = pd.read_csv(tmp_path / "out" / "vehicles.csv")["note"]
    assert "not among the reviewed pictures" in notes[0] and pd.isna(notes[1])


def test_masked_pictures_are_not_overwritten(run, photos, cloud):
    assert run(photos, "--view", "rear", "--mask-only") == 0
    assert run(photos, "--view", "rear", "--backend", "gemini") == 1
    assert cloud.requests == []


def test_nothing_is_sent_without_the_masking_models(run, photos, cloud, model_files, tmp_path, capsys):
    (tmp_path / "models" / "face_model").unlink()
    assert run(photos, "--view", "rear", "--backend", "gemini") == 1
    assert cloud.requests == [] and "face_model" in capsys.readouterr().err


def test_a_front_view_without_a_vehicle_is_not_sent(run, photos, cloud, tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "largest_vehicle", lambda model, image: None)
    assert run(photos, "--backend", "gemini") == 0
    assert cloud.requests == []
    assert pd.read_csv(tmp_path / "out" / "vehicles.csv")["note"].str.contains("windshield").all()


def test_a_local_model_needs_no_masking_model(run, photos, cloud, model_files, tmp_path, monkeypatch):
    seen = []

    class FakeLocal:
        def __init__(self, url, model):
            assert url.startswith("http://localhost")

        def identify(self, image, prompt):
            seen.append(image.shape)
            return Identification("Honda", "CR-V", "2019-2020", "SUV")

    (tmp_path / "models" / "plate_model").unlink()
    monkeypatch.setattr(cli, "LocalBackend", FakeLocal)
    assert run(photos, "--view", "rear", "--backend", "local") == 0
    assert seen == [(480, 640, 3)] * 2 and cloud.requests == []
    assert pd.read_csv(tmp_path / "out" / "vehicles.csv")["make"].tolist() == ["Honda"] * 2


def test_the_program_stops_asking_after_three_failures_in_a_row(run, photos, tmp_path, monkeypatch):
    asked = []

    class NoAnswer:
        def __init__(self, url, model):
            pass

        def identify(self, image, prompt):
            asked.append(1)
            raise BackendError("no answer")

    for name in "cdef":
        (photos / f"{name}.jpg").write_bytes((photos / "a.jpg").read_bytes())
    monkeypatch.setattr(cli, "LocalBackend", NoAnswer)
    assert run(photos, "--view", "rear", "--backend", "local") == 0
    table = pd.read_csv(tmp_path / "out" / "vehicles.csv")
    assert len(asked) == 3 and len(table) == 6 and (table["emission_level"] == "type").all()


# -------------------------------------------------------------------------------------------------- emission factors
def test_vehicle_level_factor_of_an_identified_vehicle(run, photos, cloud, tmp_path):
    pytest.importorskip("google.genai")
    cloud.reply = "Make: Honda\nModel: CR-V\nYear: 2019-2020\nColor: Blue\nType: SUV"
    assert run(photos, "--view", "rear", "--backend", "gemini") == 0
    table = pd.read_csv(tmp_path / "out" / "vehicles.csv")
    assert table["emission_level"].tolist() == ["vehicle"] * 2
    assert table["NOx_g_km"].tolist() == pytest.approx([(0.3 + 0.4) / 2] * 2)


def test_an_unknown_vehicle_keeps_its_yolo_type_and_gets_the_type_average(run, photos, cloud, tmp_path):
    pytest.importorskip("google.genai")
    cloud.reply = "Make: Unknown\nModel: Unknown\nYear: Unknown\nColor: Blue\nType: SUV"
    assert run(photos, "--view", "rear", "--backend", "gemini") == 0
    table = pd.read_csv(tmp_path / "out" / "vehicles.csv")
    assert table["yolo_type"].tolist() == ["car"] * 2 and table["emission_level"].tolist() == ["type"] * 2
    assert table["NOx_g_km"].tolist() == pytest.approx([(0.1 + 3 * 0.2) / 4] * 2)


def test_traffic_video(run, video, cloud, tmp_path, monkeypatch):
    rows = boxes_of(1, range(0, 35)) + boxes_of(2, range(45, 90)) + boxes_of(3, range(0, 60), x0=5, class_id=2)
    frames = [(f, np.zeros((HEIGHT, WIDTH, 3), np.uint8), [r for r in rows if r[0] == f]) for f in range(90)]
    monkeypatch.setattr(cli, "track_video", lambda model, path, camera: iter(frames))
    assert run(video, "--camera", "traffic") == 0
    summary = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert summary["vehicles"] == 1 and summary["by_type"] == {"car": 1} and summary["factor_level"] == {"type": 1}
    assert summary["fleet_average"] == {"NOx_g_km": 0.175} and cloud.requests == []


def test_street_video(run, video, cloud, tmp_path, monkeypatch):
    pytest.importorskip("google.genai")
    rows = boxes_of(1, range(0, 35)) + boxes_of(2, range(0, 20), x0=150, class_id=2)
    frames = [(f, white(HEIGHT, WIDTH), [r for r in rows if r[0] == f]) for f in range(90)]
    monkeypatch.setattr(cli, "track_video", lambda model, path, camera: iter(frames))
    assert run(video, "--camera", "street", "--backend", "gemini") == 0
    assert len(cloud.requests) == 1                                  # all boxes have the same size: one crop
    table = pd.read_csv(tmp_path / "out" / "vehicles.csv")
    assert table[["vehicle", "yolo_type", "make"]].values.tolist() == [[1, "car", "Honda"]]


# ------------------------------------------------------------------------------------------------------------ config
def test_config(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("recording_year: 2026\ndatabases: {epa_fuel_economy: data/vehicles.csv}\n")
    settings = load_config(path)
    assert settings["databases"]["epa_fuel_economy"] == tmp_path.resolve() / "data" / "vehicles.csv"
    assert settings["vlm"]["gemini_model"] == "gemini-3.8-flash" and settings["emissions"]["year"] == "middle"
    path.write_text("masking: {plate_modell: x.onnx}\n")
    with pytest.raises(ValueError, match="plate_modell"):
        load_config(path)
