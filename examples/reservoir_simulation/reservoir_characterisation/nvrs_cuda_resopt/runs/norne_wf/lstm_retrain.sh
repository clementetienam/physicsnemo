#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
# Author: Clement Etienam
#
# The two LSTM well models on the current NVRS well data (data_train_peaceman.pkl.gz), then every
# well model on the held-out members (compare_well_models.py).  Ada only.  Log: well_models_110/lstm_retrain.log
set -uo pipefail
H=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); R=$(cd "$H/../.." && pwd)
source /root/physicsnemo_venv/bin/activate
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 NORNE_VAL_FRAC=0.0909091 PYTHONUNBUFFERED=1 MLFLOW_ALLOW_FILE_STORE=true
cd "$R/surrogate/src"
echo "== lstm states start ($(date))"; python train_well_lstm.py --gp 1; echo "== lstm states exit $? ($(date))"
echo "== lstm rock start ($(date))"; python train_rate_proxy.py --backbone lstm --gp 1; echo "== lstm rock exit $? ($(date))"
cd "$H" && python compare_well_models.py 2>&1 | grep -v "Warning\|load_model"; echo "== compare_well_models exit $? ($(date))"
