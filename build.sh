#!/bin/bash
set -eu
source "$(dirname "$0")/env.sh"
cd outdoor_registration/vendor
python setup.py build_ext --inplace
python -c 'import torch,geotransformer.ext;print(geotransformer.ext.__file__)'
