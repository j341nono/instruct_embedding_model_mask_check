#!/bin/bash

export PYTHONPATH="./"

set -x 

uv run src/instruct_model_mask_check.py