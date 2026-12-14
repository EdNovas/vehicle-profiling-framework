"""Command line of the framework.

    python -m vehicle_profiling INPUT --config config.yaml --out results

INPUT is a video, a picture of one vehicle, or a folder with such pictures. A video from a traffic camera gives the
vehicle count and the vehicle types. A street-level video also gives crops of each tracked vehicle, which can be
identified. The results are vehicles.csv (one row per vehicle), summary.json, and the folder masked/ with the masked
pictures, which are the only ones that a cloud model can get.
"""
import argparse
import hashlib
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .config import load_config, required
from .counting import count_vehicles, track_table
from .crops import Crop, CropBank, cut_out
from .databases import VehicleDatabases, choose_powertrain
from .detection import box_table, camera_type, is_motor_vehicle, largest_vehicle, load_yolo, track_video, video_info
from .emissions import EmissionFactors, vehicle_class
from .masking import Masker, MaskingError
from .speed import RoadPlane, track_speeds
from .vlm import (CROP_PROMPT, REAR_PHOTO_PROMPT, BackendError, GeminiBackend, Identification, LocalBackend,
                  combine)
from .years import parse_years

PICTURES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
STOP_AFTER_FAILURES = 3            # no more requests after this many failed ones in a row


@dataclass
class Vehicle:
    number: int                    # track number, or the position of the picture in the folder
    values: dict                   # its row in vehicles.csv
    pictures: list = field(default_factory=list)         # Crop objects, the largest one first

    def note(self, text):
        self.values["note"] = "; ".join(filter(None, [self.values.get("note"), text]))


def main(argv=None):
    args = _arguments(argv)
    try:
        _run(args)
    except (MaskingError, BackendError, OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


def _arguments(argv):
    parser = argparse.ArgumentParser(prog="python -m vehicle_profiling",
                                     description="Vehicle profiling from traffic video for emission modeling.")
    parser.add_argument("input", type=Path, help="video, picture of one vehicle, or folder with such pictures")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"), help="see config.example.yaml")
    parser.add_argument("--out", type=Path, default=Path("results"), help="folder for the results")
    parser.add_argument("--camera", choices=["auto", "traffic", "street"], default="auto",
                        help="type of the camera of a video; auto asks the gate model")
    parser.add_argument("--view", choices=["front", "rear"], default="front",
                        help="front (default): the windshield is cut away before a picture is sent; rear: only for "
                             "vehicles seen from behind")
    parser.add_argument("--backend", choices=["none", "gemini", "local"], default="none",
                        help="model that names make, model and model years; gemini gets masked pictures only")
    stop = parser.add_mutually_exclusive_group()
    stop.add_argument("--mask-only", action="store_true",
                      help="write the masked pictures to OUT/masked and stop, so that a person can look at them")
    stop.add_argument("--reviewed", action="store_true",
                      help="send only the masked pictures that are still in OUT/masked after a run with --mask-only")
    args = parser.parse_args(argv)
    if args.reviewed and args.backend != "gemini":
        parser.error("--reviewed needs --backend gemini")
    return args


def _run(args):
    settings = load_config(args.config)
    if not args.input.exists():
        raise FileNotFoundError(f"input not found: {args.input}")
    is_video = args.input.is_file() and args.input.suffix.lower() not in PICTURES
    args.out.mkdir(parents=True, exist_ok=True)

    # Everything that the cloud model needs is checked before the video is processed.
    masked = None
    if args.mask_only or args.backend == "gemini":
        masked = MaskedFolder(args.out / "masked", Masker(args.view, **settings["masking"]), args.reviewed)
    identifier = _Identifier(args, settings, masked, whole_photos=not is_video)
    details = None if args.mask_only else _Details(settings, use_databases=args.backend != "none")

    summary = {"input": args.input.name}
    vehicles = _video(args, settings, summary) if is_video else _pictures(args, settings)
    rows = []
    for vehicle in vehicles:
        # Without a masker the pictures stay on this computer, because the cloud backend cannot be made without one.
        pictures = masked.mask(vehicle) if masked else [(crop.image, crop.area_share) for crop in vehicle.pictures]
        if details:
            details.add(vehicle, identifier.identify(vehicle, pictures))
        rows.append({"vehicle": vehicle.number, **vehicle.values})
    if masked and not args.reviewed:
        masked.write_list()
    if args.mask_only:
        print(f"{len(masked.files)} masked pictures are in {masked.folder}. Nothing was sent. Please look at them and "
              "delete those that must not be sent. Then run again with --backend gemini --reviewed.")
        return
    table = pd.DataFrame(rows)
    table.to_csv(args.out / "vehicles.csv", index=False)
    summary.update(_summary(table, details.substances))
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


# ------------------------------------------------------------------------------------------------- videos, pictures
def _video(args, settings, summary):
    """Gate model, detection, tracking, MFCR, and the counting steps or the crops (Sections 2.3 to 2.6)."""
    info = video_info(args.input)
    camera = args.camera
    if camera == "auto":
        camera = camera_type(load_yolo(required(settings, "detection", "gate")), args.input)
    summary["camera"] = camera
    model = load_yolo(required(settings, "detection", f"{camera}_expert"))
    wanted = args.mask_only or args.backend != "none"
    bank = CropBank(skip_cut_off=args.view == "front") if wanted and camera == "street" else None
    if wanted and not bank:
        print("Traffic camera videos are too low in resolution for make and model. Only the count and the vehicle "
              "types are given.")
    if camera == "traffic" and not 24 <= info.fps <= 36:
        print(f"Warning: this video has {info.fps:.1f} frames per second. The counting steps were tested at 30.")

    rows = []
    for number, image, found in track_video(model, args.input, camera):
        rows += found
        for _, track, _, _, *box in found if bank else ():
            bank.add(track, number, image, box)
    boxes = box_table(rows)
    if camera == "traffic":
        tracks, boxes = count_vehicles(boxes, model.names, args.input, info, settings["counting"]["zone"])
        tracks = tracks[tracks["counted"]].drop(columns="counted")
    else:
        tracks = track_table(boxes, model.names, info)
        tracks = tracks[tracks["vehicle_type"].map(is_motor_vehicle).astype(bool)]

    speeds = _speeds(boxes, settings["speed"], info.fps)
    best_first = sorted((t for t in tracks["track"] if bank and bank.crops(t)),
                        key=lambda t: bank.crops(t)[0].area_share, reverse=True)
    chosen = set(best_first[:settings["vlm"]["max_vehicles"]])
    for track, vehicle_type, first, last, n_frames in tracks.itertuples(index=False):
        vehicle = Vehicle(track, {"yolo_type": vehicle_type, "first_frame": first, "last_frame": last,
                                  "n_frames": n_frames})
        if speeds is not None:
            vehicle.values["speed_km_h"] = speeds.get(track)
        if track in chosen:
            vehicle.pictures = bank.crops(track)
        elif bank:
            vehicle.note("over the limit max_vehicles" if bank.crops(track) else "no picture is large enough")
        yield vehicle


def _speeds(boxes, settings, fps):
    if not settings["points"]:
        return None
    plane = RoadPlane(settings["points"], settings["width_m"], settings["length_m"])
    if settings["wheelbase_marks"]:
        plane.use_wheelbases(pd.read_csv(settings["wheelbase_marks"]))
    return {track: round(speed, 1) for track, speed in track_speeds(boxes, plane, fps).items()}


def _pictures(args, settings):
    """One vehicle per picture: the largest one that the street expert finds."""
    folder = args.input.is_dir()
    files = sorted(p for p in args.input.iterdir() if p.suffix.lower() in PICTURES) if folder else [args.input]
    if not files:
        raise FileNotFoundError(f"no pictures in {args.input}")
    model = load_yolo(required(settings, "detection", "street_expert"))
    for number, path in enumerate(files, start=1):
        vehicle = Vehicle(number, {"file": path.name, "yolo_type": None})
        image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            vehicle.note("the picture cannot be read")
            yield vehicle
            continue
        found = largest_vehicle(model, image)
        if found:
            vehicle.values["yolo_type"], box = found
        if args.view == "front" and found:
            image, box = cut_out(image, box)
        vehicle.pictures = [Crop(image, box if found else None, area_share=1.0, frame=0)]
        yield vehicle


# ------------------------------------------------------------------------------------------- masking, identification
class MaskedFolder:
    """The masked pictures, also as files, so that a person can look at them before or after they are sent."""

    def __init__(self, folder, masker, reviewed):
        self.folder, self.masker, self.reviewed, self.files = folder, masker, reviewed, []
        present = sorted(folder.glob("*.jpg")) if folder.is_dir() else []
        if reviewed and not present:
            raise FileNotFoundError(f"no pictures in {folder}. Run with --mask-only first")
        if present and not reviewed:
            raise FileExistsError(f"{folder} already holds pictures. Use --reviewed to send them, or another --out")
        self._approved = {hashlib.sha256(path.read_bytes()).hexdigest() for path in present}
        folder.mkdir(parents=True, exist_ok=True)

    def mask(self, vehicle):
        """[(MaskedImage, weight)] of the pictures of a vehicle that may be sent."""
        result = []
        for number, crop in enumerate(vehicle.pictures, start=1):
            try:
                picture = self.masker.mask(crop.image, crop.vehicle_box)
            except MaskingError as error:
                vehicle.note(f"picture {number} not sent: {error}")
                continue
            if self.reviewed and picture.fingerprint not in self._approved:
                vehicle.note(f"picture {number} not sent: it is not among the reviewed pictures")
                continue
            if not self.reviewed:
                self._write(vehicle, number, picture)
            result.append((picture, crop.area_share))
        return result

    def _write(self, vehicle, number, picture):
        name = f"{vehicle.number}_{number}.jpg"
        (self.folder / name).write_bytes(picture.jpeg)
        kinds = [kind for kind, *_ in picture.boxes]
        self.files.append({"file": name, "source": vehicle.values.get("file", f"track {vehicle.number}"),
                           "plates_masked": kinds.count("plate"), "faces_masked": kinds.count("face")})

    def write_list(self):
        """masking.csv: pictures without a masked plate come first, because these need the closest look."""
        table = pd.DataFrame(self.files, columns=["file", "source", "plates_masked", "faces_masked"])
        table.sort_values("plates_masked", kind="stable").to_csv(self.folder / "masking.csv", index=False)


class _Identifier:
    """Asks the chosen model about each vehicle and stops after several failed requests in a row."""

    def __init__(self, args, settings, masked, whole_photos):
        vlm = settings["vlm"]
        self.backend, self.failures = None, 0
        if args.backend == "gemini" and not args.mask_only:
            self.backend = GeminiBackend(masked.masker, vlm["gemini_model"])
        elif args.backend == "local" and not args.mask_only:
            self.backend = LocalBackend(vlm["local_url"], vlm["local_model"])
        if self.backend and not settings["recording_year"]:
            raise ValueError("the setting 'recording_year' is missing in the configuration file")
        self.prompt = REAR_PHOTO_PROMPT if whole_photos and args.view == "rear" else CROP_PROMPT

    def identify(self, vehicle, pictures):
        if not self.backend or not pictures:
            return Identification()
        if self.failures >= STOP_AFTER_FAILURES:
            vehicle.note("not identified: the model did not answer before")
            return Identification()
        try:
            answer = combine([(self.backend.identify(image, self.prompt), weight) for image, weight in pictures])
            self.failures = 0
            return answer
        except BackendError as error:
            self.failures += 1
            vehicle.note(f"not identified: {error}")
            return Identification()


# --------------------------------------------------------------------------------------- vehicle data, emission factors
class _Details:
    """Adds the values of the databases and the emission factors to the row of a vehicle (Sections 2.7 and 2.8)."""

    def __init__(self, settings, use_databases):
        self.recording_year, self.year = settings["recording_year"], settings["emissions"]["year"]
        files = settings["emissions"]
        self.factors = EmissionFactors(files["factors"], files["fleet"]) if files["factors"] else None
        self.substances = self.factors.substances if self.factors else []
        databases = settings["databases"]
        self.databases = (VehicleDatabases(**databases) if use_databases and databases["epa_fuel_economy"] else None)

    def add(self, vehicle, answer):
        vehicle.values.update({name: getattr(answer, name) for name in
                               ("make", "model", "years", "body_type", "color", "badge")})
        years = parse_years(answer.years, self.recording_year) if answer.years else None
        powertrain = None
        if answer.named:
            powertrain = choose_powertrain((), answer.model, answer.badge)
            if years and self.databases:
                data = self.databases.look_up(answer.make, answer.model, years, answer.badge)
                powertrain = data.pop("powertrain")
                vehicle.values.update(data)
            vehicle.values["powertrain"] = powertrain
        if self.factors:
            self._add_factors(vehicle, answer, years, powertrain)

    def _add_factors(self, vehicle, answer, years, powertrain):
        """Vehicle-level factors, or the average of the type if the make, the model or the model years are unknown."""
        kind = vehicle_class(answer.named and answer.body_type or vehicle.values["yolo_type"])
        factors, level = None, "vehicle"
        if kind and answer.named and years:
            factors = self.factors.of_vehicle(kind, powertrain, years, self.year)
        if kind and factors is None:
            factors, level = self.factors.of_type(kind), "type"
        vehicle.values.update(moves_class=kind, emission_level=level if factors else None)
        vehicle.values.update({f"{name}_g_km": round(value, 6) for name, value in (factors or {}).items()})


def _summary(table, substances):
    if table.empty:
        return {"vehicles": 0}
    summary = {"vehicles": len(table), "by_type": table["yolo_type"].fillna("unknown").value_counts().to_dict(),
               "identified": int(table[["make", "model"]].notna().all(axis=1).sum())}
    columns = [f"{name}_g_km" for name in substances if f"{name}_g_km" in table]
    if columns:
        summary["factor_level"] = table["emission_level"].fillna("none").value_counts().to_dict()
        summary["fleet_average"] = {name: round(float(value), 6) for name, value in table[columns].mean().items()}
    return summary
