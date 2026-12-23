# Automatic Image Colourisation

| Black-and-white input | Colourized output |
| --- | --- |
| ![Black-and-white basketball photograph](examples/basketball_bw.png) | ![Colourized basketball photograph](examples/basketball_colorized.png) |

This project converts a black-and-white photograph into a plausible colour
image. It implements inference from **Zhang, Isola, and Efros, “Colorful Image
Colorization,” ECCV 2016** using the authors' released pretrained Caffe model
and OpenCV's DNN runtime.

## Selected paper and method

Zhang et al. formulate automatic colourisation as classification over 313
quantised colours in CIE Lab `ab` space rather than direct regression. During
training, rare colours are reweighted to discourage the dull, desaturated
answer favoured by ordinary squared-error regression. At inference, the model
receives the image's `L` (lightness) channel, predicts `a` and `b`, then combines
them with the original full-resolution lightness channel.

- [Paper (ECCV 2016)](https://arxiv.org/abs/1603.08511)
- [Authors' project page and released model](https://richzhang.github.io/colorization/)
- [Reference OpenCV DNN implementation](https://docs.opencv.org/4.x/d6/d39/samples_2dnn_2colorization_8cpp-example.html)

Related research includes:

- Levin, Lischinski, and Weiss, [Colorization using
  Optimization](https://www.cs.huji.ac.il/w~yweiss/Colorization/) (SIGGRAPH
  2004): propagates sparse user colour scribbles using local intensity
  similarity.
- Iizuka, Simo-Serra, and Ishikawa, [Let there be
  Color!](https://iizuka.cs.tsukuba.ac.jp/projects/colorization/en/) (SIGGRAPH
  2016): combines global semantic and local image features.
- Larsson, Maire, and Shakhnarovich, [Learning Representations for Automatic
  Colorization](https://arxiv.org/abs/1603.06668) (ECCV 2016): predicts
  per-pixel colour histograms and uses colourisation for representation
  learning.

## Run

Python 3.10+ is recommended. OpenCV is constrained below 5 because OpenCV 5
removed the Caffe importer required by the authors' released model.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python BW_to_colour.py --download-model
python BW_to_colour.py path/to/black_and_white.jpg outputs/colourized.png
```

The model download is about 129 MB and is ignored by Git. The command accepts
common image formats supported by OpenCV and always reads the source as true
grayscale.

## End-to-end result

The implementation was tested with OpenCV's public `basketball1.png` sample,
converted explicitly to one-channel grayscale. The source and generated images
are displayed at the top of this README.

The 640×480 output preserved the input dimensions. Its mean Lab chroma distance
from neutral grey was 26.46, and 93% of pixels had a chroma distance greater
than 5. These measurements are a smoke test that the model produced colour;
they do not claim that the hallucinated colours match historical ground truth.

## Test

```bash
pytest -q
```

The unit tests use a tiny deterministic stand-in for the neural network. The
integration test runs automatically when the downloaded model and sample image
are present; otherwise it is skipped.

## Why the original prototype was replaced

The original script depended on obsolete Theano-era Keras APIs, expected a
missing `imagenet1` directory containing exactly 43 files, and ran training at
module import time. More importantly, it split OpenCV BGR channels and called
them luminance/chrominance, so the learning target was not a valid colour-space
representation. This version uses Lab channels as specified by the selected
paper, preserves the source resolution, validates inputs, and separates model
download, inference, and testing.
