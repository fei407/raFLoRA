# (ICLR 2027) Preventing Rank Collapse in Federated Low-Rank Adaptation with Client Heterogeneity (raFLoRA)

🎉 **raFLoRA** has been accepted to [ICLR 2027](https://iclr.cc/)! See you in **San Francisco**!

This repository provides the official implementation of **raFLoRA**, introduced in [Preventing Rank Collapse in Federated Low-Rank Adaptation with Client Heterogeneity](https://openreview.net/forum?id=ZzyYLZ432M).

## Method

### Heterogeneous ranks in FedLoRA

Clients choose LoRA ranks to suit their resources and local data. The server aggregates their updates and uses truncated SVD to give each client an adapter of its assigned rank.

![One round of heterogeneous-rank FedLoRA with SVD-based allocation](Figs/fedlora.png)

### Why rank collapse occurs

FlexLoRA uses the same aggregation weights across all ranks. In the example below, only one of three equally weighted clients contributes to the highest rank partition, so its contribution shrinks to one third. This **contributor dilution** compounds over rounds.

Eventually, nearly all the global update's energy can concentrate in the directions shared by all clients, even when its algebraic rank stays unchanged. We call this **rank collapse**.

![FlexLoRA dilutes updates in rank partitions supported by fewer clients](Figs/flexlora.png)

### Rank-partitioned aggregation in raFLoRA

**raFLoRA** splits local updates at the client rank boundaries. Within each partition, the server weights clients by sample count and normalizes over only those whose rank covers that partition. It then sums the partition updates to form the global update.

![Three clients contribute to the shared partition, two to the middle partition, and one to the highest partition](Figs/raflora.png)

## Results on CIFAR-100

Both global updates have rank 64. After 100 rounds, the first eight singular directions capture nearly all the energy in FlexLoRA but only about 30% in raFLoRA (a–b). raFLoRA also maintains higher accuracy as client data becomes more heterogeneous (c) and as the minimum rank drops from 8 to 1 (d).

![Update energy by rank and CIFAR-100 accuracy across data distributions and rank configurations](Figs/results.jpg)

## Repository Overview

The repository is organized as follows:

* [fed_utils](fed_utils/): Source code for federated fine-tuning, including data partitioning, client, server and utility.
* [1-Vision](1-Vision/):  Source code federated for fine-tuning on the _CIFAR100_ dataset.
* [2-Language](2-Language/): Source code for federated fine-tuning on the _20NG_ dataset.
* [3-Math](3-Math/):  Source code for federated fine-tuning on the _GSM8K_ dataset.
* [4-Commonsense](4-Commonsense/): Source code for federated fine-tuning on _Commonsense15K_ and evaluation on _Commonsense Reasoning_ benchmarks.

## Quickstart of raFLoRA

### Step 0. Preparations

```
conda env create -f raflora_env.yml
conda activate raflora 
find . -name "*.sh" -exec chmod +x {} \;
```

Generate your Access Token from [settings/tokens](https://huggingface.co/settings/tokens) and log in.

```
hf auth login
Access Tokens:[Copy and paste your Access Tokens]
```

 Log in to your Weights & Biases account to record experimental results:

```
wandb login
Access Key:[Copy and paste your Access Tokens]
```

### Step 1. Image Classification

**Fine-tune** and **evaluate** using the [ViT-base/16](https://huggingface.co/google/vit-base-patch16-224-in21k) model in FL:

```
cd 1-Vision/scripts/
./raflora.sh
```

### Step 2. Text Classification

**Fine-tune** and **evaluate** using the [RoBERTa-base](https://huggingface.co/FacebookAI/roberta-base) model in FL:

```
cd 2-Language/scripts/
./raflora.sh
```

### Step 3. Mathematical Reasoning

Required for LLM inference during GSM8K evaluation:

```
pip install vllm==0.13.0 
```

**Fine-tune** and **evaluate** using the [Llama-3.2-3B](https://huggingface.co/meta-llama/Llama-3.2-3B) and [Llama-3.1-8B](https://huggingface.co/meta-llama/Llama-3.1-8B) models:

```
cd 3-Math/scripts/
./raflora.sh
```

### Step 4. Commonsense Reasoning

**Fine-tune** using the [Llama-3.2-3B](https://huggingface.co/meta-llama/Llama-3.2-3B) and [Llama-3.1-8B](https://huggingface.co/meta-llama/Llama-3.1-8B) models:

```
cd 4-Commonsense/scripts/
./raflora.sh
```

We reuse the evaluation datasets provided in the LLM-Adapters repository:

```bash
cd /raFLoRA/..
git clone https://github.com/AGI-Edgerunners/LLM-Adapters.git
cd LLM-Adapters
mkdir -p ../raFLoRA/4-Commonsense/evaluation/dataset
cp -r dataset/* ../raFLoRA/4-Commonsense/evaluation/dataset
```

Edit the path in [eval_all.sh](4-Commonsense/evaluation/eval_all.sh) to match the results directory:

```
cd /raFLoRA/4-Commonsense/evaluation
./eval_all.sh
```

## Citation
If you use raFLoRA in your research, please cite [our paper on OpenReview](https://openreview.net/forum?id=ZzyYLZ432M).
```
@inproceedings{wu2027raflora,
title={Preventing Rank Collapse in Federated Low-Rank Adaptation with Client Heterogeneity},
author={Wu, Fei and Hu, Jia and Min, Geyong and Wang, Shiqiang},
booktitle={The Fifeenth International Conference on Learning Representations},
year={2027},
url={https://openreview.net/forum?id=ZzyYLZ432M}
}
```
