# Vehicle profiling from traffic video

This repository holds the code of the framework described in the following paper, which is under review:

> Daming Wang and Laura Minet (University of Victoria). *Vehicle Profiling from Traffic Video for Emission Modeling: A
> Multi-Stage Framework Using Object Detection and Vision Language Models.* Manuscript under review.

The framework counts the vehicles in a traffic video and gives each of them a vehicle type. If a video or photo shows
enough detail, it also identifies the make, model, and model-year range of each vehicle, looks the vehicle up in public
databases, and selects its running exhaust emission factors from MOVES. License plates are never read. They are only
located so that they can be blacked out.

## What it does

1. **Camera type.** A gate model decides whether a video comes from a high-angle traffic camera or from a street-level
   camera, and chooses the detector that was trained for this view (YOLOv8x for traffic cameras, YOLOv12x for street
   level).
2. **Tracking and counting.** ByteTrack follows the vehicles from frame to frame. For traffic cameras, five counting
   steps remove double detections and join broken tracks before the vehicles are counted.
3. **Vehicle type.** Multi-Frame Classification Refinement (MFCR) combines the types that a vehicle got in all its
   frames into one type.
4. **Speed (optional).** Four points on the road, which you choose once per camera, give a bird's-eye view of the road
   and the distances on it.
5. **Masking.** The largest pictures of each vehicle are cut out of a street-level video. Plates and faces are blacked
   out on your computer, and the windshield is cut away in front views.
6. **Identification.** A Vision Language Model (VLM) names the make, model, and model years. This can be a cloud model
   (Gemini), which only gets masked pictures, or a model on your own computer (for example Gemma 3 27B in Ollama or LM
   Studio).
7. **Vehicle data.** The answer is matched with the EPA fuel economy file, the Canadian Vehicle Specifications, and the
   EPA test car list.
8. **Emission factors.** Each vehicle gets the MOVES factors of its class, model year, and fuel. If the VLM cannot name
   the make and model, the vehicle keeps its YOLO type and gets the average factors of this type.

## What it does not do

- It does not read license plates and does not identify people.
- It does not name the make and model in traffic camera videos, because their resolution is too low. For these videos
  you get the count, the vehicle types, and the average emission factors of these types.
- It does not run MOVES. You run MOVES yourself and save the factors as a CSV file (see [Your own tables](#your-own-tables)).
- It gives no emission factors for heavy trucks, buses, and motorcycles.
- It does not come with trained weights, videos, photos, or data.

## Installation

The code was tested with Python 3.13 on Windows 11. A GPU is not required, but videos take much longer without one.

```
python -m venv .venv
.venv\Scripts\activate              # Linux and macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Then copy `config.example.yaml` to `config.yaml` and fill in your files. Every setting is explained there.

## Files you have to get yourself

Put the model files into `models/` and the tables into `data/`, or write other paths into `config.yaml`. Git ignores
both folders. Please check the license of each file before you use it or pass it on.

| File | Needed for | Source | License |
|---|---|---|---|
| `gate.pt`, `traffic.pt`, `street.pt` | all videos and pictures | trained weights, **not part of this repository**; you can use your own YOLO weights (see below) | |
| `yolo-v9-s-608-license-plates-end2end.onnx` | masking | [open-image-models](https://github.com/ankandrew/open-image-models) | MIT |
| `face_detection_yunet_2023mar.onnx` | masking | [OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) | MIT |
| `yolov8x-oiv7.pt` | masking | [Ultralytics](https://docs.ultralytics.com/datasets/detect/open-images-v7/) | AGPL-3.0 |
| UrbanAnonymizer, `model_amp_fp16.onnx` | masking, optional third detector | UrbanAnonymizer project | CC BY-NC 4.0, no commercial use |
| Car-parts segmentation, `best.pt` | masking of all car glass, optional | [Hugging Face](https://huggingface.co/Majorburn/yolov11-carparts-seg) | AGPL-3.0 |
| `vehicles.csv` | vehicle data | [EPA fuel economy data](https://www.fueleconomy.gov/feg/download.shtml) | see the source |
| one CSV file per model year, with the year in the file name | vehicle data, optional | [Canadian Vehicle Specifications](https://open.canada.ca/data/en/dataset/913f8940-036a-45f2-a5f2-19bde76c1252) | see the source |
| CSV or XLSX files of model year 2000 or later | vehicle data, optional | [EPA test car list](https://www.epa.gov/compliance-and-fuel-economy-data/data-cars-used-testing-fuel-economy) | see the source |
| MOVES factors and registered vehicles | emission factors | your own tables, see [below](#your-own-tables) | |

Your own YOLO weights can take the place of the first three files. The gate model is a classification model with
a class named `traffic_cam`, and every other class counts as street level. The two others are detection models. The list
`MOTOR_VEHICLES` in `vehicle_profiling/detection.py` holds the class names that count as motor vehicles. A `.pt` file can
run code when it is loaded, so only use weights from a source that you trust.

## Quick start

Count and classify the vehicles of a traffic camera video:

```
python -m vehicle_profiling video.mp4 --camera traffic --out results/video
```

Identify the vehicles of a street-level video with a model on your own computer. Nothing is uploaded. Start Ollama or LM
Studio with the model first (in Ollama: `ollama pull gemma3:27b`):

```
python -m vehicle_profiling street.mp4 --camera street --backend local --out results/street
```

Identify the vehicles in a folder of rear photos with the cloud model. First write the masked pictures and stop:

```
python -m vehicle_profiling photos --view rear --out results/photos --mask-only
```

Then look at the pictures in `results/photos/masked` and delete those that must not be sent. Finally, set the
environment variable `GEMINI_API_KEY` to your own key and send the rest. The key is never written to a file:

```
$env:GEMINI_API_KEY = "your-api-key"        # Linux and macOS: export GEMINI_API_KEY="your-api-key"
python -m vehicle_profiling photos --view rear --out results/photos --backend gemini --reviewed
```

The input is a video, a picture of one vehicle, or a folder with such pictures. Use `--view rear` only if all vehicles
are seen from behind. The default `--view front` cuts the windshield away. For a video, the VLM gets up to three pictures
of each vehicle, and at most 100 vehicles (setting `max_vehicles`). Run the commands from the folder of this repository.
`python -m vehicle_profiling --help` lists all options.

### Results

- `vehicles.csv` has one row per vehicle: the YOLO type, the speed, the answer of the VLM, the values of the databases,
  the MOVES class, the emission factors in g/km, and whether they belong to this vehicle (`vehicle`) or are the average
  of its type (`type`). The column `note` says why a vehicle was not identified.
- `summary.json` has the camera type, the number of vehicles by type, and the average emission factors of the light-duty
  vehicles.
- `masked/` holds the masked pictures, and only these can be sent to the cloud model. `masked/masking.csv` lists how many
  plates and faces were masked in each of them.

## Privacy

Pictures of vehicles can show license plates, faces, and people behind a windshield. The code handles them as follows:

- **Only masked pictures can be sent.** The cloud backend accepts only a `MaskedImage`, and only the masker can make one.
  Everything else raises an error. There is no option that sends an unmasked picture. If a masking model is missing or
  broken, the program stops before anything is sent.
- **Plates and faces are masked in every picture**, in front views and in rear views. Every plate and face that the
  detectors find is filled with solid black. It is not blurred, because a blur can sometimes be reversed.
- **Front views lose the windshield.** Only the lower 55% of the box around the vehicle is kept, so the upper part with
  the windshield is cut away and not only covered. We chose this cut because it needs no additional model. A picture is
  refused if no vehicle is found, or if the vehicle touches the lower edge of the picture, because the windshield could
  then be in the part that is kept.
- **Rear views keep the glass.** It shows the shape of the vehicle, and without it the make and model are harder to
  identify. If you want to mask all glass anyway, give the car-parts model in the setting `glass_model`.
- **No metadata is left.** The masked pixels are encoded as a new JPEG file, so the EXIF data and the GPS position of the
  original file are not in it. Only the new file and the text of the prompt are sent.
- **You can look first.** With `--mask-only`, nothing is sent. With `--reviewed`, only the pictures that you left in the
  folder are sent. The program compares them by fingerprint, so a changed picture is not sent either. Without these two
  options, the masked pictures are sent directly and a copy is kept in `masked/`.
- **No prompt asks for a license plate**, and only the make, model, years, body type, color, and powertrain badge of a
  reply are kept.
- **Everything else stays on your computer.** Unmasked crops are kept in memory only. The local backend only accepts an
  address on your own computer and refuses model names with "cloud", because Ollama can run such models on the internet.
  The usage statistics of Ultralytics and ONNX Runtime are switched off.

Please keep the following in mind:

- **The detectors can miss a plate or a face.** No detector finds all of them. Look at the masked pictures before you
  send them, and start with the first rows of `masking.csv`, which are the pictures without a masked plate.
- Only plates, faces, and the windshield of the main vehicle are handled. A person on the sidewalk, a name on a van, or a
  street sign stays visible, and so do the windshields of other vehicles in the picture.
- The windshield of a bus or a heavy truck reaches lower than that of a car, so a part of it can stay in a front view.
- The program cannot check that `--view rear` is right. With this option, the windshield of a vehicle that is seen from
  the front is not masked.
- Two detectors look for plates and two for faces. A box is masked even if only one of them reports it and is not sure,
  which sometimes hides a badge or a lamp as well. The only exception are uncertain boxes of more than 4% of the picture,
  because the front of a car is sometimes taken for a large face. If you add UrbanAnonymizer as a third detector, a box is
  only masked if two detectors agree on it or if the main detector is sure alone.
- These checks prevent mistakes. They cannot stop a person who changes the code.
- Masking does not replace the legal authority to record vehicles, nor a privacy impact assessment where one is required.

## How the code maps to the paper

| Step | Code | Paper |
|---|---|---|
| Order of the steps, fallback to the type average | `cli.py` | Section 2.1 |
| Gate model | `detection.py` | Section 2.3 |
| Traffic expert and street expert | `detection.py` | Section 2.4 |
| ByteTrack and the five counting steps | `detection.py`, `counting.py`, `data/bytetrack_traffic.yaml` | Section 2.5, Supplement S2 |
| Speed | `speed.py` | Section 2.5 |
| MFCR | `mfcr.py` | Section 2.6 |
| Largest crops of each vehicle | `crops.py` | Section 2.1, Supplement S3 |
| Masking before a cloud model | `masking.py` | Section 4.3 |
| Prompts, replies, model-year ranges | `vlm.py`, `years.py` | Section 2.7, Supplement S3 |
| Vehicle databases and powertrain | `databases.py`, `data/model_names.yaml` | Section 2.7, Supplement S5 |
| Vehicle-level and type-level emission factors | `emissions.py` | Section 2.8, Supplement S6 |

All files are in the folder `vehicle_profiling`. `config.py` reads the settings.

## Your own tables

All tables are CSV files. The vehicle classes are `passenger car` (cars) and `passenger truck` (SUVs, pickups, and vans).

**MOVES factors** (`emissions: factors`): running exhaust emission factors in g/km, one row per class, model year, and
fuel. You can use other substances, and each column gives one column in the results. The fuels are `gasoline` and
`diesel`. Hybrids get the gasoline factors, and electric vehicles get 0. Supplement S6 lists the MOVES settings of the
paper.

```
vehicle_class,model_year,fuel,NOx,CO,HC,CO2
```

**Registered vehicles** (`emissions: fleet`): number of registered vehicles in your region, with the fuel `electricity`
for electric vehicles. The average factor of a type is the mean over all its registered vehicles.

```
vehicle_class,model_year,fuel,count
```

**Wheelbase marks** (`speed: wheelbase_marks`, optional): the points where the front and the rear wheel of a vehicle touch
the road, in pixels, with its wheelbase from the Canadian Vehicle Specifications. They correct the size of the rectangle
on the road.

```
vehicle,front_x,front_y,rear_x,rear_y,wheelbase_cm
```

## Limits

- The counting steps are made for traffic cameras with about 30 frames per second. For a street-level video, the results
  have one row per track, which is not a tested vehicle count.
- The gate model can be wrong, above all for unusual camera positions. Check `camera` in `summary.json`, or set
  `--camera` yourself.
- The traffic expert was trained on the cameras of the MIO-TCD dataset and may be less accurate for other cameras.
- The speed depends on the four points and assumes a flat road. The result is the median speed of each vehicle.
- A VLM can be wrong, and its answer can change from one request to the next. It gives a range of model years, not the
  exact year.
- The databases are matched by make, model, model years, and powertrain. Trim and body style are not used, so each value
  is the mean (for the certification values, the median) over all matching versions of a model.
- Another version of Ultralytics can change the tracks and therefore the count.

## Tests

```
python -m pytest
```

The tests use pictures that are drawn by code. They need no model files, no key, and no internet connection.

## License

Copyright (C) 2026 Daming Wang and Laura Minet.

The code has the GNU Affero General Public License v3.0 (see [LICENSE](LICENSE)), because it uses Ultralytics YOLO, which
has the same license. The model files and the data have their own licenses.

## Citation

```
@unpublished{wang_vehicle_profiling,
  author = {Wang, Daming and Minet, Laura},
  title  = {Vehicle Profiling from Traffic Video for Emission Modeling: A Multi-Stage Framework Using Object Detection
            and Vision Language Models},
  note   = {Manuscript under review}
}
```
