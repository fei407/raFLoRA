# Preventing Rank Collapse in Federated Low-Rank Adaptation with Client Heterogeneity

This repository provides the official implementation of the paper (raFLoRA): **Preventing Rank Collapse in Federated Low-Rank Adaptation with Client Heterogeneity.**

The code is implemented from scratch, leveraging HuggingFace’s `Dataset`, `Trainer`, and `PEFT` modules, together with Flower’s `flwr_datasets`.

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
