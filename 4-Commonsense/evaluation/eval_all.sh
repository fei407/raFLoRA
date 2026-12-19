#!/bin/bash

python multi_dataset_eval.py "../outputs/Llama-3.2-3B/commonsense15k/RTX5090_hetlora-niid-a1-hetero1-seed0/"
python multi_dataset_eval.py "../outputs/Llama-3.2-3B/commonsense15k/RTX5090_flora-niid-a1-hetero1-seed0/"
python multi_dataset_eval.py "../outputs/Llama-3.2-3B/commonsense15k/RTX5090_flexlora-niid-a1-hetero1-seed0/"
python multi_dataset_eval.py "../outputs/Llama-3.2-3B/commonsense15k/RTX5090_raflora-niid-a1-hetero1-seed0/"