# -*- coding: utf-8 -*-
import os

# Get the root path where the code file is located
ROOT_PATH = os.path.abspath(os.path.join(__file__, "..", "..", ".."))
DATA_PATH = "/home/czq/python/data/2025/AD/TAB"
RESOURCE_PATH = "/home/czq/python/resource/2025/TAB"
# Build the path to the dataset folder
FORECASTING_DATASET_PATH = os.path.join(DATA_PATH, "dataset", "forecasting")
ST_FORECASTING_DATASET_PATH = os.path.join(DATA_PATH, "dataset", "st_forecasting")
ANOMALY_DETECT_DATASET_PATH = os.path.join(DATA_PATH, "dataset", "anomaly_detect")

# Profile Path
CONFIG_PATH = os.path.join(ROOT_PATH, "config")

# third-party library path
THIRD_PARTY_PATH = os.path.join(ROOT_PATH, "ts_benchmark", "baselines", "third_party")
