"""Settings from a YAML file. config.example.yaml explains every setting."""
import copy
from pathlib import Path

import yaml

DEFAULTS = {
    "recording_year": None,
    "detection": {"gate": None, "traffic_expert": None, "street_expert": None},
    "counting": {"zone": None},
    "speed": {"points": None, "width_m": 3.5, "length_m": 10.0, "wheelbase_marks": None},
    "masking": {"plate_model": None, "face_model": None, "open_images_model": None, "urban_anonymizer": None,
                "glass_model": None},
    "vlm": {"gemini_model": "gemini-3.8-flash", "local_url": "http://localhost:11434/v1",
            "local_model": "gemma3:27b", "max_vehicles": 100},
    "databases": {"epa_fuel_economy": None, "cvs_folder": None, "epa_test_cars": None},
    "emissions": {"factors": None, "fleet": None, "year": "middle"},
}
# Settings that name a file or folder. A relative path starts at the folder of the configuration file.
PATHS = {
    "detection": ("gate", "traffic_expert", "street_expert"),
    "speed": ("wheelbase_marks",),
    "masking": ("plate_model", "face_model", "open_images_model", "urban_anonymizer", "glass_model"),
    "databases": ("epa_fuel_economy", "cvs_folder", "epa_test_cars"),
    "emissions": ("factors", "fleet"),
}


def load_config(path):
    """The settings of a file on top of the defaults. An unknown name is an error, so that a typing error is noticed."""
    path = Path(path)
    given = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    settings = copy.deepcopy(DEFAULTS)
    for section, values in given.items():
        if section not in settings:
            raise ValueError(f"{path.name}: unknown setting '{section}'")
        if not isinstance(settings[section], dict):
            settings[section] = values
            continue
        for name, value in (values or {}).items():
            if name not in settings[section]:
                raise ValueError(f"{path.name}: unknown setting '{section}: {name}'")
            settings[section][name] = value
    for section, names in PATHS.items():
        for name in names:
            if settings[section][name]:
                settings[section][name] = path.resolve().parent / settings[section][name]
    return settings


def required(settings, section, name):
    """A setting that the chosen step cannot run without."""
    if not settings[section][name]:
        raise ValueError(f"the setting '{section}: {name}' is missing in the configuration file")
    return settings[section][name]
