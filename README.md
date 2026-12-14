# Vehicle profiling from traffic video

This is the code of the framework in the following paper, which is under review:

> Daming Wang and Laura Minet (University of Victoria). *Vehicle Profiling from Traffic Video for Emission Modeling: A
> Multi-Stage Framework Using Object Detection and Vision Language Models.*

The framework counts and classifies the vehicles in a traffic video. If the pictures show enough detail, a Vision Language
Model (VLM) also names the make, model, and model years of each vehicle. The vehicle is then matched with public vehicle
databases and with emission factors from MOVES.

## Installation

The code was tested with Python 3.13. A GPU is recommended for videos.

```
pip install -r requirements.txt
```

Copy `config.example.yaml` to `config.yaml` and fill in the paths of your files. Every setting is explained there.

## Files you need

The repository contains no trained weights and no data.

- **Detection:** your own YOLO weights for traffic cameras and for street-level cameras.
- **Masking**, only for the cloud model: [plate detector](https://github.com/ankandrew/open-image-models),
  [face detector](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet), and
  [YOLOv8x trained on Open Images](https://docs.ultralytics.com/datasets/detect/open-images-v7/).
- **Vehicle data:** [EPA fuel economy data](https://www.fueleconomy.gov/feg/download.shtml) and, if you like, the
  [Canadian Vehicle Specifications](https://open.canada.ca/data/en/dataset/913f8940-036a-45f2-a5f2-19bde76c1252) and the
  [EPA test car list](https://www.epa.gov/compliance-and-fuel-economy-data/data-cars-used-testing-fuel-economy).
- **Emission factors:** your own MOVES factors and the registered vehicles of your region as CSV files.

## Usage

Count and classify the vehicles of a traffic camera video:

```
python -m vehicle_profiling video.mp4 --camera traffic --out results/video
```

Identify the vehicles of a street-level video with a model on your own computer (Ollama or LM Studio):

```
python -m vehicle_profiling street.mp4 --camera street --backend local --out results/street
```

Identify the vehicles in a folder of rear photos with Gemini. The first command only blacks out plates and faces and saves
the pictures in `results/photos/masked`. Look at them and delete those that must not be sent, because the detectors can
miss a plate or a face. The second command sends the rest. It needs your API key in the environment variable
`GEMINI_API_KEY`.

```
python -m vehicle_profiling photos --view rear --out results/photos --mask-only
python -m vehicle_profiling photos --view rear --out results/photos --backend gemini --reviewed
```

The results are in `vehicles.csv`, with one row per vehicle, and in `summary.json`, with the counts and the average emission
factors. `python -m vehicle_profiling --help` lists all options.

## License

Copyright (C) 2026 Daming Wang and Laura Minet. The code has the [GNU Affero General Public License v3.0](LICENSE). The model
files and the data have their own licenses.
