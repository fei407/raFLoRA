import os
import copy
from dataclasses import dataclass, field
from typing import Optional, List

import torch
import numpy as np
import math
import wandb
from tqdm import tqdm

from transformers import (
    HfArgumentParser,
    set_seed,
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    DataCollatorForSeq2Seq,
)

from flwr_datasets import FederatedDataset
from flwr_datasets.partitioner import IidPartitioner, DirichletPartitioner

from fed_utils.client import GeneralClient
from fed_utils.server import Server
from fed_utils.utils import (
    client_selection,
    upload_params,
    download_params,
    compute_communication_byte,
)

from peft import LoraConfig, get_peft_model

@dataclass
class FLArguments:
    run_mode: str = field(default="dev", metadata={"help": "'dev':train and evaluate few samples or 'std':complete process"})
    fl_method: str = field(default="raflora", metadata={"help": "'fedfft', 'fedit', 'hetlora', 'flora', 'flexlora', 'raflora'"})
    total_rounds: int = field(default=100, metadata={"help": "total fl rounds"})
    total_clients: int = field(default=100, metadata={"help": "total fl clients"})
    participation_frac: float = field(default=0.1, metadata={"help": "ratio of clients per round"})
    data_distribution: str = field(default="iid", metadata={"help": "'iid' or 'niid' or 'path':pathological distribution"})
    niid_alpha: float = field(default=1, metadata={"help": "Dirichlet Function: the lower the alpha, the higher the degree of heterogeneity"})
    n_class_per_client: int = field(default=10, metadata={"help": "Number of classes per client for pathological partitioning"})
    partition_mode: str = field(default="dir", metadata={"help": "'dir' for Dirichlet or 'uni' for uniform"})
    rank_range: List[int] = field(default_factory=lambda: [1, 4, 16, 64, 256], metadata={"help": "the range of ranks"})
    rank_distribution: List[float] = field(default_factory=lambda: [0.2, 0.2, 0.2, 0.2, 0.2], metadata={"help": "the distribution of ranks, it must match the quantity in 'rank_range'"})
    svd_opt: bool = field(default=True, metadata={"help": "use svd_lowrank"})
    svd_niter: int = field(default=10, metadata={"help": "niter in svd_niter"})
    lr_scheduler: str = field(default="linear", metadata={"help": "Type of learning rate scheduler: 'linear', 'cosine', or 'constant'"})

@dataclass
class DataArguments:
    dataset_name: str = field(default="commonsense15k", metadata={"help": "commonsense15k"})
    max_seq_length: int = field(default=512, metadata={"help": "maximum sequence length"})

@dataclass
class ModelArguments:
    model_name: str = field(default="Llama-3.2-3B", metadata={"help": "'Llama-3.2-1B' or 'Llama-3.2-3B' or 'Llama-3.1-8B'"})

@dataclass
class PEFTArguments:
    peft_method: str = field(default="lora", metadata={"help": "'lora'"})
    lora_rank: int = field(default=8, metadata={"help": "lora rank"})
    scaling_method: str = field(default="fixed", metadata={"help": "'lora' or 'rslora' or 'fixed'"})
    lora_alpha : Optional[int] = field(default=16, metadata={"help": "scaling factor of LoRA"})
    peft_inserted_modules: List[str] = field(
        default_factory=lambda: ["q_proj", "v_proj"],
        # default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        metadata={"help": ""}
    )

DATASET_NAME_TO_URL = {
    "commonsense15k": "anonymous/Commonsense-15K",
}
MODEL_NAME_TO_URL = {
    "Llama-3.2-1B": "meta-llama/Llama-3.2-1B",
    "Llama-3.2-3B": "meta-llama/Llama-3.2-3B",
    "Llama-3.1-8B": "meta-llama/Llama-3.1-8B",
}

def get_trainable_params_dict(model):
    specific_layers = ["classifier"]
    total_p = sum(p.numel() for p in model.parameters())
    trainable_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
    cls_p = sum(
        p.numel()
        for n, p in model.named_parameters()
        if p.requires_grad and any(layer in n for layer in specific_layers)
    )
    peft_p = trainable_p - cls_p
    return {
        "total_p": total_p,
        "trainable_p": trainable_p,
        "peft_p": peft_p,
        "cls_p": cls_p,
    }

def print_trainable_parameters(model):
    params_dict = get_trainable_params_dict(model)
    total_p = params_dict["total_p"]
    trainable_p = params_dict["trainable_p"]
    peft_p = params_dict["peft_p"]
    cls_p = params_dict["cls_p"]

    print(
        f"Trainable Params(exc. cls): {peft_p:,} || "
        f"Total Params: {total_p:,} || "
        f"Trainable%(exc. cls): {100 * peft_p / total_p:.4f}"
    )

def setup_environment(seed):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"
    os.environ["PYTHONHASHSEED"] = "0"

    torch.use_deterministic_algorithms(True)
    print(f"Use Deterministic Algorithms: {str(torch.are_deterministic_algorithms_enabled())}\n" )

    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return device


def initialize_client_ranks(fl_args):
    total_clients = fl_args.total_clients
    rank_range = fl_args.rank_range
    rank_distribution = fl_args.rank_distribution
    fl_method = fl_args.fl_method

    if fl_method not in ["hetlora", "flora", "flexlora", "raflora"]:
        return None

    if len(rank_range) != len(rank_distribution):
        raise ValueError("rank_range and rank_distribution must have same length!")

    if abs(sum(rank_distribution) - 1.0) > 1e-6:
        raise ValueError("rank_distribution must sum to 1.0!")

    rank_counts = [int(total_clients * p) for p in rank_distribution]
    diff = total_clients - sum(rank_counts)
    if diff > 0:
        max_idx = np.argmax(rank_distribution)
        rank_counts[max_idx] += diff

    all_ranks = []
    for rank, count in zip(rank_range, rank_counts):
        all_ranks.extend([rank] * count)

    unique, counts = np.unique(all_ranks, return_counts=True)

    print("Client Rank Distribution:")
    for rank, count in zip(unique, counts):
        percent = count / total_clients
        print(f"Rank {int(rank)}: count={int(count)}, percent={percent:.2%}")

    print(all_ranks)

    return np.array(all_ranks)

def tokenize(tokenizer, model_name, cutoff_len, prompt, add_eos_token=True):

    result = tokenizer(
        prompt,
        truncation=True,
        max_length=cutoff_len,
        padding=False,
        return_tensors=None,
    )
    if (
            result["input_ids"][-1] != tokenizer.eos_token_id
            and len(result["input_ids"]) < cutoff_len
            and add_eos_token
    ):
        result["input_ids"].append(tokenizer.eos_token_id)
        if "chatglm" not in model_name:
            result["attention_mask"].append(1)

    result["labels"] = result["input_ids"].copy()

    if "chatglm" in model_name:
        return {"input_ids": result["input_ids"], "labels": result["labels"]}
    else:
        return result

def generate_prompt(data_point):
    if data_point["input"]:
        return f"""Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request. 

                ### Instruction:
                {data_point["instruction"]}

                ### Input:
                {data_point["input"]}

                ### Response:
                {data_point["output"]}"""
    else:
        return f"""Below is an instruction that describes a task. Write a response that appropriately completes the request.  

                ### Instruction:
                {data_point["instruction"]}

                ### Response:
                {data_point["output"]}"""

def generate_and_tokenize_prompt(data_point, tokenizer, model_name, cutoff_len):
    full_prompt = generate_prompt(data_point)
    tokenized_full_prompt = tokenize(tokenizer, model_name, cutoff_len, full_prompt)

    user_prompt = generate_prompt({**data_point, "output": ""})
    tokenized_user_prompt = tokenize(tokenizer, model_name, cutoff_len, user_prompt, add_eos_token=False)
    user_prompt_len = len(tokenized_user_prompt["input_ids"])

    tokenized_full_prompt["labels"] = [
                                          -100
                                      ] * user_prompt_len + tokenized_full_prompt["labels"][
                                                            user_prompt_len:
                                                            ]
    return tokenized_full_prompt

def prepare_datasets(fl_args, data_args, tokenizer, model_name):
    dataset_url = DATASET_NAME_TO_URL[data_args.dataset_name]
    print(f"Dataset name: {data_args.dataset_name}")
    print(f"Distribution: {fl_args.data_distribution}")

    if fl_args.data_distribution == "iid":
        partitioner = IidPartitioner(num_partitions=fl_args.total_clients)
    elif fl_args.data_distribution == "niid":
        partitioner = DirichletPartitioner(
            num_partitions=fl_args.total_clients,
            partition_by="answer",
            alpha=fl_args.niid_alpha,
        )
    else:
        raise ValueError(f"Unknown distribution: {fl_args.data_distribution}")

    fds = FederatedDataset(
        dataset=dataset_url,
        partitioners={"train": partitioner},
    )

    client_datasets = {}
    for i in range(fl_args.total_clients):
        partition = fds.load_partition(i)
        processed_partition = partition.map(
            lambda x: generate_and_tokenize_prompt(
                x, tokenizer, model_name, data_args.max_seq_length
            ),
            remove_columns=partition.column_names,
        )
        client_datasets[i] = processed_partition

    test_dataset = fds.load_split("validation")
    test_dataset = test_dataset.map(
        lambda x: generate_and_tokenize_prompt(x, tokenizer, model_name, data_args.max_seq_length),
        remove_columns=test_dataset.column_names,
    )

    return client_datasets, test_dataset


def initialize_broadcast_container(base_model, fl_args, peft_args):
    broadcast_container = {}

    if fl_args.fl_method == "fedfft":
        for name, param in base_model.named_parameters():
            broadcast_container[name] = param.detach().cpu().clone()

    elif fl_args.fl_method == "fedit":
        tmp_model = copy.deepcopy(base_model)

        lora_config = LoraConfig(
            r=peft_args.lora_rank,
            target_modules=peft_args.peft_inserted_modules,
        )
        tmp_model = get_peft_model(tmp_model, lora_config)

        for name, param in tmp_model.named_parameters():
            if "lora_" in name or "classifier" in name:
                broadcast_container[name] = param.detach().cpu().clone()

    elif fl_args.fl_method == "flora":
        rmax = max(fl_args.rank_range)
        tmp_model = copy.deepcopy(base_model)

        lora_config = LoraConfig(
            r=rmax,
            target_modules=peft_args.peft_inserted_modules,
        )
        tmp_model = get_peft_model(tmp_model, lora_config)

        for name, param in tmp_model.named_parameters():
            if "lora_" in name or "classifier" in name:
                broadcast_container[name] = param.detach().cpu().clone()

    elif fl_args.fl_method in ["hetlora", "flexlora", "raflora"]:
        broadcast_container["cls"] = {}

        for i, r in enumerate(fl_args.rank_range):
            tmp_model = copy.deepcopy(base_model)

            lora_config = LoraConfig(
                r=r,
                target_modules=peft_args.peft_inserted_modules,
            )
            tmp_model = get_peft_model(tmp_model, lora_config)

            broadcast_container[f"rank_{r}"] = {}
            for name, param in tmp_model.named_parameters():
                if "lora_" in name:
                    broadcast_container[f"rank_{r}"][name] = param.detach().cpu().clone()
                elif "classifier" in name:
                    broadcast_container["cls"][name] = param.detach().cpu().clone()

            del tmp_model
            torch.cuda.empty_cache()

    else:
        raise ValueError(f"Unknown fl_method: {fl_args.fl_method}")

    return broadcast_container


def fed_finetuning():
    print("🚀🚀🚀 Federated Fine-tuning is running! 🚀🚀🚀")
    parser = HfArgumentParser((FLArguments, DataArguments, ModelArguments, PEFTArguments, TrainingArguments))
    fl_args, data_args, model_args, peft_args, training_args = parser.parse_args_into_dataclasses()

    # for developing
    if fl_args.run_mode == "dev":
        os.environ["WANDB_MODE"] = "disabled"
        training_args.num_train_epochs=1
        training_args.per_device_train_batch_size=4
        training_args.per_device_eval_batch_size=4
        training_args.learning_rate=5e-4
        training_args.seed=0
        peft_args.lora_rank=8
        peft_args.peft_inserted_modules=["q_proj"]
        fl_args.rank_range=[8, 16, 32, 48, 64]
        fl_args.data_distribution = "iid"
        fl_args.niid_alpha = 1
        fl_args.n_class_per_client=20
        fl_args.participation_frac=0.02
        fl_args.fl_method = "raflora"
        data_args.dataset_name = "commonsense15k"

    training_args.gradient_accumulation_steps=4
    training_args.lr_scheduler_type = "constant"
    training_args.log_strategy = "no"
    training_args.eval_strategy = "no"
    training_args.save_strategy = "no"
    training_args.remove_unused_columns = False
    training_args.report_to="none"

    print(f"[fl_args]: {fl_args}")
    print(f"[data_args]: {data_args}")
    print(f"[model_args]: {model_args}")
    print(f"[peft_args]: {peft_args}")

    device = setup_environment(training_args.seed)

    wandb.init(
        project="raFLoRA-Commonsense",
        name=training_args.output_dir,
    )

    #  Ranks Initialization for hetero-fedlora
    all_ranks = initialize_client_ranks(fl_args)

    # Model & Processor Initialization
    model_name = model_args.model_name
    model_url = MODEL_NAME_TO_URL[model_name]
    tokenizer = AutoTokenizer.from_pretrained(model_url, use_fast=True)

    tokenizer.pad_token_id = 0  # unk token,  we want this to be different from the eos token
    tokenizer.padding_side = "left"

    base_model = AutoModelForCausalLM.from_pretrained(model_url)

    for name, param in base_model.named_parameters():
            param.requires_grad = False

    # for name, param in base_model.named_parameters():
    #     print(f"Parameter: {name}, Shape: {param.shape}, Dtype: {param.dtype}, Trainable: {param.requires_grad}, device: {param.device}")

    # Dataset Division
    client_datasets, test_dataset = prepare_datasets(fl_args, data_args, tokenizer, model_name)

    data_collator = DataCollatorForSeq2Seq(
        tokenizer,
        pad_to_multiple_of=8,
        return_tensors="pt",
        padding=True
    )

    # print("Exiting the program after logging trainable parameters.")
    # sys.exit("Program terminated intentionally after logging trainable parameters.")

    # Parameter Initialization
    comm_download_list = []
    comm_upload_list = []
    best_eval_ppl = float("inf")
    best_loss = float('inf')
    best_round = 0
    max_lr = training_args.learning_rate

    lora_alpha = peft_args.lora_rank if (peft_args.scaling_method == "fixed") else peft_args.lora_alpha

    broadcast_container = initialize_broadcast_container(
        base_model=base_model,
        fl_args=fl_args,
        peft_args=peft_args,
    )

    for rd in tqdm(range(fl_args.total_rounds)):
        upload_container = {}
        total_comm_download = 0
        total_comm_upload = 0

        print(f"🚀 Round [{rd + 1}/{fl_args.total_rounds}] 🚀")
        selected_clients = client_selection(fl_args.total_clients, fl_args.participation_frac, training_args.seed, rd)
        print(f"Selected Clients ID: {selected_clients}")

        # 10% warmup
        warmup_rounds = int(0.1 * fl_args.total_rounds)
        if rd < warmup_rounds:
            # linear warmup: 0 -> max_lr
            cur_lr = max_lr * (rd + 1) / warmup_rounds
        else:
            decay_rounds = fl_args.total_rounds - warmup_rounds
            progress = (rd - warmup_rounds) / decay_rounds

            if fl_args.lr_scheduler == "linear":
                cur_lr = max_lr * (1 - progress)
            elif fl_args.lr_scheduler == "cosine":
                cur_lr = 0.5 * max_lr * (1 + math.cos(math.pi * progress))
            elif fl_args.lr_scheduler == "constant":
                cur_lr = max_lr
            else:
                raise ValueError(f"Unsupported scheduler type: {fl_args.lr_scheduler}")
        cur_lr = max(cur_lr, 1e-7)

        print(f"Round [{rd + 1}/{fl_args.total_rounds}] | Current Learning Rate = {cur_lr:.6f}")
        training_args.learning_rate = cur_lr

        for idx, cid in enumerate(selected_clients):
            client = GeneralClient(cid)
            local_dataset = client_datasets[cid]
            local_model = copy.deepcopy(base_model)
            r = None

            if fl_args.fl_method == "fedfft":
                pass
            elif fl_args.fl_method == "fedit":
                r = peft_args.lora_rank
                lora_config = LoraConfig(
                    r=peft_args.lora_rank,
                    lora_alpha=lora_alpha,
                    target_modules=peft_args.peft_inserted_modules,
                )
                local_model = get_peft_model(local_model, lora_config)
            elif fl_args.fl_method == "flora":
                r = all_ranks[cid]
                lora_alpha = r if peft_args.scaling_method == "fixed" else peft_args.lora_alpha

                lora_config = LoraConfig(
                    r=r,
                    lora_alpha=lora_alpha,
                    target_modules=peft_args.peft_inserted_modules,
                )
                local_model = get_peft_model(local_model, lora_config)
            elif fl_args.fl_method in ["hetlora", "flexlora", "raflora"]:
                r = all_ranks[cid]
                lora_alpha = r if peft_args.scaling_method == "fixed" else peft_args.lora_alpha

                lora_config = LoraConfig(
                    r=r,
                    lora_alpha=lora_alpha,
                    target_modules=peft_args.peft_inserted_modules,
                )
                local_model = get_peft_model(local_model, lora_config)
            if fl_args.fl_method == "fedfft":
                print(
                    f"\nRound [{rd + 1}/{fl_args.total_rounds}] | Client [{idx + 1}/{len(selected_clients)}] | Client ID [{cid}] "
                    f"| Dataset Size [{len(local_dataset)}] ")
            else:
                print(
                    f"\nRound [{rd + 1}/{fl_args.total_rounds}] | Client [{idx + 1}/{len(selected_clients)}] | Client ID [{cid}] "
                    f"| Rank = {r} | Dataset Size [{len(local_dataset)}] ")

            print(f"⬇️ Step 1: Downloading Parameters from the Server...")
            comm_params = download_params(broadcast_container, fl_args.fl_method, r)

            client.load_params(local_model, comm_params, fl_args.fl_method)
            if fl_args.fl_method == "flora":
                local_model = local_model.merge_and_unload()
                lora_config = LoraConfig(
                    r=r,
                    lora_alpha=lora_alpha,
                    target_modules=peft_args.peft_inserted_modules,
                )
                local_model = get_peft_model(local_model, lora_config)

            # Freeze and enable layers
            if fl_args.fl_method == "fedfft":
                for _, param in local_model.named_parameters():
                    param.requires_grad = True
            elif fl_args.fl_method in ["fedit", "hetlora", "flora", "flexlora", "raflora"]:
                for _, param in local_model.named_parameters():
                    param.requires_grad = False
                for name, param in local_model.named_parameters():
                    if "lora_" in name or "classifier" in name:
                        param.requires_grad = True

            comm_download = compute_communication_byte(comm_params)
            total_comm_download += comm_download

            print(f"🔥 Step 2: Training Local Model...")
            local_model, train_loss, peak_memory_usage, train_samples_per_second = client.train(local_model, local_dataset, training_args, data_collator)
            local_model.cpu()

            print(f"⬆️ Step 3: Uploading Parameters from the Client...")
            num_samples = len(local_dataset)
            upload_container[f"client_{cid}"] = upload_params(local_model, fl_args.fl_method, train_loss, num_samples)
            comm_params = upload_container[f"client_{cid}"]["params"]

            comm_upload = compute_communication_byte(comm_params)
            total_comm_upload += comm_upload

            print(f"Round {rd + 1} Summary, Client {cid}: "
                  f"Peak Memory = {peak_memory_usage:.2f} GB, "
                  f"Train Speed = {train_samples_per_second:.2f} samples/sec, "
                  f"Train Loss = {train_loss:.4f}, "
                  f"Download = {comm_download / 1024 ** 2 :.2f} MB, "
                  f"Upload = {comm_upload / 1024 ** 2:.2f} MB")

            if fl_args.fl_method == "flora" and idx == len(selected_clients) - 1:
                for name, param in local_model.named_parameters():
                    if "lora_B" in name:
                        param.data.zero_()
                local_model = local_model.merge_and_unload()
                base_model.load_state_dict(local_model.state_dict())

            del local_model
            del client
            torch.cuda.empty_cache()

        comm_download_list.append(total_comm_download)
        comm_upload_list.append(total_comm_upload)

        print(f"🎯 Step 4: Aggregating Local Models from Clients...")
        server = Server(rd + 1, data_args.dataset_name, training_args.output_dir)
        aggregated_params, global_train_loss = server.fedavg_hetero(
            upload_container=upload_container,
            fl_args=fl_args,
            peft_args=peft_args,
            broadcast_container=broadcast_container,
        )

        print(f"📈 Step 5: Evaluating Global Models...")

        eval_metrics = server.evaluation(
            base_model=base_model,
            aggregated_params=aggregated_params,
            test_dataset=test_dataset,
            fl_method=fl_args.fl_method,
            peft_args=peft_args,
            training_args=training_args,
            mode=fl_args.run_mode,
            device=device,
            tokenizer=tokenizer,
            data_collator=data_collator,
        )
        base_model.cpu()
        print(f"Evaluation Results (Round {rd + 1}): {eval_metrics}")

        eval_loss = eval_metrics.get("eval_loss")
        eval_ppl = eval_metrics.get("eval_ppl")
        all_metrics  = {
            "metrics/Total Download Overhead Per Round (MB)": total_comm_download / 1024 ** 2,
            "metrics/Total Upload Per Round (MB)": total_comm_upload / 1024 ** 2,
            "metrics/Global Train Loss": global_train_loss,
        }

        if eval_loss is not None:
            all_metrics["metrics/Eval Loss"] = eval_loss
        if eval_ppl is not None:
            all_metrics["metrics/Eval PPL"] = eval_ppl

        wandb.log(all_metrics, step=rd + 1)

        print(f"📦 Step 6: Allocating Parameters...")
        broadcast_container = server.allocation_hetero(
            aggregated_params=aggregated_params,
            fl_args=fl_args,
            peft_args=peft_args,
            device=device,
        )

        if eval_ppl is not None and eval_ppl < best_eval_ppl:
            best_eval_ppl = eval_ppl
            best_loss = eval_loss
            best_round = rd + 1

    if best_loss is not None:
        print(f"⭐⭐⭐ Best ppl: {best_eval_ppl:.2f} "
              f"(Round {best_round}) at loss: {best_loss:.4f} ⭐⭐⭐")
    else:
        print(f"⭐⭐⭐ Best ppl: {best_eval_ppl:.2f} "
              f"(Round {best_round}) ⭐⭐⭐")
    wandb.log({"metrics/Best Eval PPL": best_eval_ppl})
    print(f"🎉🎉🎉 Federated Fine-tuning completed! 🎉🎉🎉")

if __name__ == "__main__":
    fed_finetuning()