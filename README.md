# Crevasse Hydrology U-Net

[![AGU Advances Paper - 10.1029/2025AV002150](https://img.shields.io/badge/AGU_Advances_Paper-10.31223%2FX5H45B-2ea44f)](https://doi.org/10.1029/2025AV002150) 
[![Zenodo Archive - 10.5281/zenodo.19496372](https://img.shields.io/badge/Zenodo_Archive-10.5281%2Fzenodo.19496372-blue)](https://doi.org/10.5281/zenodo.19496372)

![The model U-Net architecture](./images/architecture.jpg "The model U-Net architecture")

![U-Net classification results example](./images/S2A_MSIL2A_20230725T151811_R068_T22WED_20240817T234816_prediction.jpg "U-Net classification results example")


This repository contains a [TensorFlow](https://www.tensorflow.org/) model, alongside associated Python functions and Jupyter notebooks, to run a U-Net model trained to detect supraglacial water across the Greenland Ice Sheet using Sentinel-2 data. The training data focussed specifically on better optimising the model to detect water within ponded crevasse fields, but the binary mask produced by the model is useful for classifying both lakes and ponded crevasse fields (it is less useful for rivers and slush!).

The model is associated with the following manuscript, which should be cited if used:

> Chudley, T. R., Stokes, C. R., Lea, J. M., Winterbottom, T., Law, R., Clason, C. C., Wytiahlowsky, H. E., and Dechow, J. L. (2026). Seasonal ice dynamics control the timing of crevasse drainage at a fast-flowing outlet glacier. _AGU Advances_. _7_(3), e2025AV002150, [DOI: 10.1029/2025AV002150](https://doi.org/10.1029/2025AV002150)

## Notes on Installation

An `environment.yml` file is included to provide an outline of the required files to run the scripts in this directory, but this is optional - advanced users will simply need to have a working version of `tensorflow` installed and make use of the provided `.keras` file within the `model` directory.

For users less experienced with using deep learning toolkits, note that installation of machine learning toolkits may be a bit more complicated than you are usually used to, and a typical e.g. `conda` install might not work right off the bat. For instance, MacOS users wishing to take advance of Metal chips may have to play around with the [custom `tensorflow-metal` install](https://developer.apple.com/metal/tensorflow-plugin/).

## Notes on Use

At its most basic, the model accepts a $5*X*Y$ five-channel input array, where the five channels are ordered as the red, green, blue, near infra-red, and short-wave infrared bands of Sentinel-2.

The full Jupyter Notebook `example.ipynb` provides a complete workflow for downloading and applying the model, with additional helpful functions within `inference_utils.py` for chipping and running the model.

This work is licensed under a
[Creative Commons Attribution 4.0 International License][cc-by].

[![CC BY 4.0][cc-by-image]][cc-by]

[cc-by]: http://creativecommons.org/licenses/by/4.0/
[cc-by-image]: https://i.creativecommons.org/l/by/4.0/88x31.png
