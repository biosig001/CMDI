# CMDI

This repository implements the model and benchmark scripts for the paper:
"CMDI: Enhancing Reconstruction-based Multivariate Time Series Anomaly Detection via Complementary Mask-guided Diffusion Imputation".



## Project Layout
- `ts_benchmark/baselines/own/CMDI` - CMDI model implementation and components
- `scripts/run_benchmark.py` - benchmark entry point
- `scripts/CMDI.sh` - example run script
- `config/unfixed_detect_score_multi_config.json` - evaluation configuration
- `ts_benchmark/common/constant.py` - data and resource path configuration



## Data and Path Setup
This project follows the TAB data layout. Before running, update:
- `ts_benchmark/common/constant.py`
  - `DATA_PATH` - dataset root
  - `RESOURCE_PATH` - resource root (pretrained weights, caches)

Expected example structure:
- `DATA_PATH/dataset/anomaly_detect`

## Quick Start
Example command (same as `scripts/CMDI.sh`):

```bash
python ./scripts/run_benchmark.py \
  --config-path "unfixed_detect_score_multi_config.json" \
  --data-name-list "synthetic_glo0.048.csv" \
  --model-name "own.CMDI" \
  --gpus 0 \
  --num-workers 1 \
  --timeout 60000 \
  --save-path "score/CMDI" \
  --model-hyper-params "{\"lr\": 0.001, \"seq_len\": 192, \"batch_size\": 256}" \
  --seed 2023 \
  --using_pretrain 0
```

Outputs are written to the directory specified by `--save-path`.


## Acknowledgements
This project builds on the TAB framework:
https://github.com/decisionintelligence/TAB
