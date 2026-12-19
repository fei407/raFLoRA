import os
import time
import math
import json
import copy
import re
from fractions import Fraction

import torch
import numpy as np
import evaluate

from transformers import (
    TrainingArguments,
    Trainer,
    EvalPrediction,
)

glue_tasks = ["cola", "mnli", "mrpc", "qnli", "qqp", "rte", "sst2", "stsb"]

class Server:
    def __init__(self, fl_round, task_name, output_dir, is_regression=False):
        self.fl_round = fl_round
        self.is_regression = is_regression
        self.output_dir = output_dir
        self.task_name = task_name

        if task_name == "gsm8k":
            self.metric = None
            print(f"The dataset {task_name} uses GSM8K numeric answer accuracy.")
        if task_name == "commonsense15k":
            self.metric = None
            print(f"The dataset {task_name} uses PPL.")
        else:
            metric_name = "glue" if task_name in glue_tasks else "mse" if is_regression else "accuracy"
            self.metric = evaluate.load(metric_name, task_name) if metric_name == "glue" else evaluate.load(metric_name)
            print(f"The dataset {task_name} uses metric {metric_name.upper()}.")

    def compute_metrics(self, p: EvalPrediction):
        preds = p.predictions[0] if isinstance(p.predictions, tuple) else p.predictions
        preds = np.squeeze(preds) if self.is_regression else np.argmax(preds, axis=1)
        result = self.metric.compute(predictions=preds, references=p.label_ids)
        if len(result) > 1:
            result["combined_score"] = np.mean(list(result.values())).item()
        return result

    def _is_number(self, s):
        try:
            float(s)
            return True
        except ValueError:
            return False

    def _extract_answer_number(self, completion):
        parts = completion.split("The answer is: ")
        if len(parts) <= 1:
            return None
        extract_ans = parts[-1].strip()
        match = re.search(r"[\-+]?\d*[\.,/]?\d+", extract_ans)
        if not match:
            return None
        token = match.group().replace(",", "")
        if "/" in token:
            num, denom = token.split("/", 1)
            if not (self._is_number(num) and self._is_number(denom)):
                return None
            if float(denom) == 0.0:
                return round(float(num))
            try:
                frac = Fraction(token)
                return round(float(frac.numerator / frac.denominator))
            except Exception:
                return None
        else:
            try:
                v = float(token)
                if math.isinf(v):
                    return None
                return round(v)
            except Exception:
                return None

    def _extract_gt_answer(self, answer_text):
        if "####" in answer_text:
            gt = answer_text.split("####")[-1].strip()
        else:
            gt = answer_text.strip()
        gt = gt.replace(",", "")
        try:
            if "/" in gt:
                frac = Fraction(gt)
                return float(frac.numerator / frac.denominator)
            return float(gt)
        except Exception:
            return None


    def save_info(self, save_path, info):
        os.makedirs(os.path.dirname(save_path), exist_ok=True)

        if os.path.exists(save_path):
            with open(save_path, "r") as f:
                all_info = json.load(f)
        else:
            all_info = []

        all_info.append(info)

        with open(save_path, "w") as f:
            json.dump(all_info, f, indent=2)

    def compute_weighted_train_loss(self, upload_container, total_samples):
        weighted_loss = sum(
            data["train_loss"] * data["num_samples"] / total_samples
            for data in upload_container.values()
        )

        return weighted_loss

    def compute_scaling(self, r, scaling_method, lora_alpha):
        if scaling_method == "lora":
            return lora_alpha / r
        elif scaling_method == "rslora":
            return lora_alpha / math.sqrt(r)
        elif scaling_method == "fixed":
            return 1
        else:
            raise ValueError(f"Unknown scaling method: {scaling_method}")

    def fedavg_simple(self, upload_container, param_names, total_samples):
        aggregated = {}

        for param_name in param_names:
            weighted_sum = None

            for data in upload_container.values():
                weight = data["num_samples"] / total_samples
                param = data["params"][param_name]

                if weighted_sum is None:
                    weighted_sum = torch.zeros_like(param, dtype=torch.float32)

                weighted_sum += weight * param

            aggregated[param_name] = weighted_sum

        return aggregated

    def fedavg_delta_w(self, upload_container, lora_A_names, total_samples, scaling_method, lora_alpha):
        aggregated = {}

        for lora_A_name in lora_A_names:
            lora_B_name = lora_A_name.replace("lora_A", "lora_B")
            delta_W_name = lora_A_name.replace("lora_A", "delta_w")

            client_delta_Ws = {}
            for cid, data in upload_container.items():
                params = data["params"]
                A = params[lora_A_name]
                B = params[lora_B_name]
                r = A.shape[0]

                scaling = self.compute_scaling(r, scaling_method, lora_alpha)
                delta_w = scaling * (B @ A)
                client_delta_Ws[cid] = delta_w

            weighted_sum = None
            for cid, data in upload_container.items():
                weight = data["num_samples"] / total_samples
                delta_w = client_delta_Ws[cid]

                if weighted_sum is None:
                    weighted_sum = torch.zeros_like(delta_w, dtype=torch.float32)

                weighted_sum += weight * delta_w

            aggregated[delta_W_name] = weighted_sum

        return aggregated

    def pad_max_rank_client(self, upload_container, broadcast_container, fl_args, lora_A_names):
        rmax = max(fl_args.rank_range)
        rmax_key = f"rank_{rmax}"
        if rmax_key not in broadcast_container:
            print(f"[Warning] {rmax_key} not found in broadcast_container, skip padding")
            return upload_container

        ref_layer = lora_A_names[0]
        client_ranks = {cid: data["params"][ref_layer].shape[0] for cid, data in upload_container.items()}
        rmax_cur = max(client_ranks.values())

        if rmax_cur >= rmax:
            return upload_container

        max_rank_cid = next(cid for cid, rk in client_ranks.items() if rk == rmax_cur)

        max_client_params = upload_container[max_rank_cid]["params"]
        broadcast_params = broadcast_container[rmax_key]

        for lora_A_name in lora_A_names:
            lora_B_name = lora_A_name.replace("lora_A", "lora_B")

            if lora_A_name not in broadcast_params or lora_B_name not in broadcast_params:
                print(f"[Warning] Unable to fill {lora_A_name}, {rmax_key} missing A/B")
                continue

            A_cur = max_client_params[lora_A_name]
            B_cur = max_client_params[lora_B_name]
            r_cur = A_cur.shape[0]

            pad_A = broadcast_params[lora_A_name][r_cur:rmax, :]
            pad_B = broadcast_params[lora_B_name][:, r_cur:rmax]

            max_client_params[lora_A_name] = torch.cat([A_cur, pad_A], dim=0)
            max_client_params[lora_B_name] = torch.cat([B_cur, pad_B], dim=1)

            print(f"[LOG] Padding: {max_rank_cid} | {lora_A_name}: rank {r_cur} → {rmax}, filled {rmax - r_cur}")

        return upload_container

    def zeropadding_lora(self, upload_container, fl_args, lora_A_names, scaling_method, lora_alpha):
        rmax = max(fl_args.rank_range)

        for cid, data in upload_container.items():
            client_params = data["params"]

            for lora_A_name in lora_A_names:
                lora_B_name = lora_A_name.replace("lora_A", "lora_B")

                if lora_A_name not in client_params or lora_B_name not in client_params:
                    print(f"[Warning] {cid} missing {lora_A_name} or {lora_B_name}, skip")
                    continue

                A_cur = client_params[lora_A_name]
                B_cur = client_params[lora_B_name]
                r_cur = A_cur.shape[0]

                if r_cur >= rmax:
                    continue

                # lora_A: (r, d) -> (rmax, d)
                # lora_B: (d, r) -> (d, rmax)
                pad_size = rmax - r_cur

                scaling = self.compute_scaling(r_cur, scaling_method, lora_alpha)
                B_cur = scaling * B_cur

                pad_A = torch.zeros(pad_size, A_cur.shape[1], dtype=A_cur.dtype, device=A_cur.device)
                pad_B = torch.zeros(B_cur.shape[0], pad_size, dtype=B_cur.dtype, device=B_cur.device)

                client_params[lora_A_name] = torch.cat([A_cur, pad_A], dim=0)
                client_params[lora_B_name] = torch.cat([B_cur, pad_B], dim=1)

                # print(f"[Zero Padding] {cid} | {lora_A_name}: rank {r_cur} → {rmax}, padded {pad_size} with zeros")

        return upload_container

    def fedavg_stacked_lora(self, upload_container, lora_A_names, total_samples, scaling_method, lora_alpha):
        aggregated = {}

        for lora_A_name in lora_A_names:
            lora_B_name = lora_A_name.replace("lora_A", "lora_B")

            A_parts = []
            B_parts = []

            for cid, data in upload_container.items():
                params = data["params"]
                A = params[lora_A_name]
                B = params[lora_B_name]
                r = A.shape[0]

                weight = data["num_samples"] / total_samples
                scaling = self.compute_scaling(r, scaling_method, lora_alpha)

                A_parts.append(A)
                B_parts.append(weight * scaling * B)

            A_stacked = torch.cat(A_parts, dim=0)
            B_stacked = torch.cat(B_parts, dim=1)

            aggregated[lora_A_name] = A_stacked
            aggregated[lora_B_name] = B_stacked

        return aggregated


    def fedavg_hetero(self, upload_container, fl_args, peft_args, broadcast_container):
        scaling_method = peft_args.scaling_method
        lora_alpha = peft_args.lora_alpha

        total_samples = sum(data["num_samples"] for data in upload_container.values())
        global_train_loss = self.compute_weighted_train_loss(upload_container, total_samples)
        first_client_params = next(iter(upload_container.values()))["params"]

        if fl_args.fl_method in ["fedfft", "fedit"]:
            aggregated_params = self.fedavg_simple(upload_container, first_client_params.keys(), total_samples)
        elif fl_args.fl_method == "hetlora":
            lora_A_names = [name for name in first_client_params.keys() if "lora_A" in name]
            # to make sure rmax_cur==rmax
            upload_container = self.pad_max_rank_client(upload_container, broadcast_container, fl_args, lora_A_names)
            upload_container = self.zeropadding_lora(upload_container, fl_args, lora_A_names, scaling_method, lora_alpha)

            aggregated_params = self.fedavg_simple(upload_container, first_client_params.keys(), total_samples)
        elif fl_args.fl_method == "flora":
            lora_A_names = [name for name in first_client_params.keys() if "lora_A" in name]
            classifier_names = [name for name in first_client_params.keys() if "classifier" in name]
            aggregated_params = self.fedavg_simple(upload_container, classifier_names, total_samples)
            # to make sure rmax_cur==rmax
            upload_container = self.pad_max_rank_client(upload_container, broadcast_container, fl_args, lora_A_names)

            lora_aggregated = self.fedavg_stacked_lora(upload_container, lora_A_names, total_samples, scaling_method, lora_alpha)

            aggregated_params.update(lora_aggregated)
        elif fl_args.fl_method == "flexlora":
            lora_A_names = [name for name in first_client_params.keys() if "lora_A" in name]
            classifier_names = [name for name in first_client_params.keys() if "classifier" in name]
            aggregated_params = self.fedavg_simple(upload_container, classifier_names, total_samples)
            # to make sure rmax_cur==rmax
            upload_container = self.pad_max_rank_client(upload_container, broadcast_container, fl_args, lora_A_names)

            lora_aggregated = self.fedavg_delta_w(upload_container, lora_A_names, total_samples, scaling_method, lora_alpha)
            aggregated_params.update(lora_aggregated)
        elif fl_args.fl_method == "raflora":
            lora_A_names = [name for name in first_client_params.keys() if "lora_A" in name]
            classifier_names = [name for name in first_client_params.keys() if "classifier" in name]
            aggregated_params = self.fedavg_simple(upload_container, classifier_names, total_samples)
            # to make sure rmax_cur==rmax
            upload_container = self.pad_max_rank_client(upload_container, broadcast_container, fl_args, lora_A_names)

            aggregated = {}
            for lora_A_name in lora_A_names:
                lora_B_name = lora_A_name.replace("lora_A", "lora_B")
                delta_W_name = lora_A_name.replace("lora_A", "delta_w")

                first_data = next(iter(upload_container.values()))
                A_shape = first_data["params"][lora_A_name].shape
                B_shape = first_data["params"][lora_B_name].shape
                out_dim, in_dim = B_shape[0], A_shape[1]

                aggregated_deltaW = torch.zeros((out_dim, in_dim), dtype=torch.float32)
                for i, high in enumerate(fl_args.rank_range):
                    low = 1 if i == 0 else fl_args.rank_range[i - 1] + 1
                    seg_clients = {
                        cid: data for cid, data in upload_container.items()
                        if data["params"][lora_A_name].shape[0] >= high
                    }

                    if not seg_clients:
                        continue

                    segment_total = sum(data["num_samples"] for data in seg_clients.values())
                    segment_deltaW  = torch.zeros((out_dim, in_dim), dtype=torch.float32)

                    for cid, data in seg_clients.items():
                        weight = data["num_samples"] / segment_total
                        params = data["params"]
                        A, B = params[lora_A_name], params[lora_B_name]
                        scaling = self.compute_scaling(A.shape[0], scaling_method, lora_alpha)
                        start_idx = low - 1
                        end_idx = high
                        A_seg = A[start_idx:end_idx, :]
                        B_seg = B[:, start_idx:end_idx]
                        segment_deltaW += weight * (scaling * (B_seg @ A_seg))

                    aggregated_deltaW += segment_deltaW

                aggregated[delta_W_name] = aggregated_deltaW

            aggregated_params.update(aggregated)
        else:
            raise ValueError(f"Unknown federated learning method: {fl_args.fl_method}")

        return aggregated_params, global_train_loss

    def get_model_param(self, model, key_path):
        module_path, param_name = key_path.rsplit('.', 1)
        return getattr(model.get_submodule(module_path), param_name)

    def update_weight(self, model, key_path, new_value):
        param = self.get_model_param(model, key_path)
        param.copy_(new_value.to(param.device))

    def add_weight(self, model, key_path, delta):
        param = self.get_model_param(model, key_path)
        param.add_(delta.to(param.device))

    def evaluation(self, base_model, aggregated_params, test_dataset, fl_method, peft_args, training_args, mode, device, tokenizer=None, data_collator=None):
        scaling_method = peft_args.scaling_method
        lora_alpha = peft_args.lora_alpha

        eval_model = copy.deepcopy(base_model)

        with torch.no_grad():
            if fl_method == "fedfft":
                eval_model.load_state_dict(aggregated_params, strict=False)
            elif fl_method == "fedit":
                lora_b_keys = [k for k in aggregated_params if "lora_B" in k]

                for key_b in lora_b_keys:
                    key_a = key_b.replace("lora_B", "lora_A")
                    base_key = key_b.replace("lora_B.default.weight", "weight").replace("base_model.model.", "")

                    try:
                        A, B = aggregated_params[key_a], aggregated_params[key_b]
                        scaling = self.compute_scaling(A.shape[0], scaling_method, lora_alpha)
                        delta_w = scaling * (B @ A)
                        self.add_weight(eval_model, base_key, delta_w)
                    except Exception as e:
                        print(f"Failed to merge LoRA for {base_key}: {e}")

                for key in aggregated_params:
                    if "classifier" in key:
                        try:
                            cls_key = key.replace("base_model.model.", "")
                            self.update_weight(eval_model, cls_key, aggregated_params[key])
                        except Exception as e:
                            print(f"Failed to update classifier {cls_key}: {e}")
            elif fl_method == "hetlora":
                lora_b_keys = [k for k in aggregated_params if "lora_B" in k]

                for key_b in lora_b_keys:
                    key_a = key_b.replace("lora_B", "lora_A")
                    base_key = key_b.replace("lora_B.default.weight", "weight").replace("base_model.model.", "")

                    try:
                        A, B = aggregated_params[key_a], aggregated_params[key_b]
                        # scaling factor has been multiplied into matrix B
                        delta_w = B @ A
                        self.add_weight(eval_model, base_key, delta_w)
                    except Exception as e:
                        print(f"Failed to merge LoRA for {base_key}: {e}")

                for key in aggregated_params:
                    if "classifier" in key:
                        try:
                            cls_key = key.replace("base_model.model.", "")
                            self.update_weight(eval_model, cls_key, aggregated_params[key])
                        except Exception as e:
                            print(f"Failed to update classifier {cls_key}: {e}")
            elif fl_method == "flora" :
                lora_b_keys = [k for k in aggregated_params if "lora_B" in k]

                for key_b in lora_b_keys:
                    key_a = key_b.replace("lora_B", "lora_A")
                    base_key = key_b.replace("lora_B.default.weight", "weight").replace("base_model.model.", "")

                    try:
                        A, B = aggregated_params[key_a], aggregated_params[key_b]
                        # scaling factor has been multiplied into matrix B
                        delta_w = B @ A
                        self.add_weight(eval_model, base_key, delta_w)
                    except Exception as e:
                        print(f"Failed to merge LoRA for {base_key}: {e}")

                for key in aggregated_params:
                    if "classifier" in key:
                        try:
                            cls_key = key.replace("base_model.model.", "")
                            self.update_weight(eval_model, cls_key, aggregated_params[key])
                        except Exception as e:
                            print(f"Failed to update classifier {cls_key}: {e}")
            elif fl_method in ["flexlora", "raflora"] :
                param_map = {name: param for name, param in eval_model.named_parameters()}

                for name_delta_W, delta_w in aggregated_params.items():
                    mapped_name = (
                        name_delta_W
                        .replace("base_model.model.", "")
                        .replace(".delta_w.default", "")
                    )

                    if mapped_name not in param_map:
                        print(f"Skipped: {mapped_name} in aggregated_params are not found in eval_model")
                        continue

                    param = param_map[mapped_name]
                    param.add_(delta_w.to(param.device, dtype=param.dtype))

        if self.task_name == "gsm8k":
            from vllm import LLM, SamplingParams
            import shutil
            eval_model.eval()
            save_dir = os.path.join(self.output_dir, "vllm_eval_model")
            os.makedirs(save_dir, exist_ok=True)
            eval_model.save_pretrained(save_dir)
            tokenizer.save_pretrained(save_dir)
            print(f"[vLLM] Model saved to {save_dir}")

            prompt_template = (
                "Below is an instruction that describes a task. "
                "Write a response that appropriately completes the request.\n\n"
                "### Instruction:\n{instruction}\n\n"
                "### Response: Let's think step by step."
            )

            eval_size = min(200, len(test_dataset)) if mode == "dev" else len(test_dataset)

            stop_tokens = ["\n\n### Instruction:"]
            if tokenizer.eos_token:
                stop_tokens.append(tokenizer.eos_token)

            sampling_params = SamplingParams(
                temperature=0.0,
                top_p=1.0,
                max_tokens=512,
                stop=stop_tokens
            )

            llm = LLM(
                model=save_dir,
                tensor_parallel_size=1,
                seed=42,
                dtype="bfloat16",
                gpu_memory_utilization=0.9,
            )

            batch_size = getattr(self, "vllm_eval_batch_size", 256)

            correct = 0
            total = 0
            invalid = 0

            for start in range(0, eval_size, batch_size):
                end = min(start + batch_size, eval_size)

                prompts = []
                gts = []
                for idx in range(start, end):
                    ex = test_dataset[idx]
                    prompts.append(prompt_template.format(instruction=ex["question"]))
                    gts.append(ex["answer"])

                outputs = llm.generate(prompts, sampling_params)

                for out, ans_text in zip(outputs, gts):
                    gen_text = out.outputs[0].text
                    y_pred = self._extract_answer_number(gen_text)
                    y_true = self._extract_gt_answer(ans_text)
                    if y_true is None:
                        continue
                    total += 1
                    if y_pred is None:
                        invalid += 1
                    else:
                        if float(y_pred) == float(y_true):
                            correct += 1

            acc = correct / total if total > 0 else 0.0

            try:
                shutil.rmtree(save_dir)
                print(f"[LOG] Cleaned up temporary model at {save_dir}")
            except Exception as e:
                print(f"[Warning] Failed to clean up {save_dir}: {e}")

            metrics = {
                "eval_accuracy": acc,
                "eval_invalid": invalid,
                "eval_total": total,
            }
            return metrics
        elif self.task_name == "commonsense15k":
            eval_model.eval()
            eval_args = TrainingArguments(
                output_dir=self.output_dir,
                per_device_eval_batch_size=training_args.per_device_eval_batch_size,
                dataloader_drop_last=False,
                remove_unused_columns=False,
                report_to="none",
            )

            trainer = Trainer(
                model=eval_model,
                args=eval_args,
                eval_dataset=test_dataset,
                data_collator=data_collator,
            )

            metrics = trainer.evaluate()

            if "eval_loss" in metrics and metrics["eval_loss"] is not None:
                try:
                    metrics["eval_ppl"] = float(math.exp(metrics["eval_loss"]))
                except OverflowError:
                    metrics["eval_ppl"] = float("inf")

            is_best = False
            if os.path.exists(os.path.join(self.output_dir, "best_metric.json")):
                with open(os.path.join(self.output_dir, "best_metric.json"), "r") as f:
                    best_metric = json.load(f)
                if metrics["eval_ppl"] < best_metric.get("eval_ppl", float("inf")):
                    is_best = True
            else:
                is_best = True

            if is_best:
                eval_model.save_pretrained(self.output_dir)
                tokenizer.save_pretrained(self.output_dir)

                with open(os.path.join(self.output_dir, "best_metric.json"), "w") as f:
                    json.dump(metrics, f, indent=2)

                print(f"Saved best model to: {self.output_dir}")
                print(f"Best eval_ppl: {metrics['eval_ppl']:.4f}")

            return metrics

        else:
            eval_args = TrainingArguments(
                output_dir=self.output_dir,
                per_device_eval_batch_size=training_args.per_device_eval_batch_size,
                dataloader_drop_last=False,
                remove_unused_columns=False,
                report_to="none",
            )

            trainer = Trainer(
                model=eval_model,
                args=eval_args,
                eval_dataset=test_dataset,
                compute_metrics=self.compute_metrics,
            )

            metrics = trainer.evaluate()

            return metrics

    def allocation_hetero(self, aggregated_params, fl_args, peft_args, device):
        fl_method = fl_args.fl_method
        rank_range = fl_args.rank_range
        svd_opt = fl_args.svd_opt
        svd_niter = fl_args.svd_niter
        scaling_method = peft_args.scaling_method
        lora_alpha = peft_args.lora_alpha

        if fl_method in ["fedfft", "fedit"]:
            broadcast_container = {name: param.detach().clone() for name, param in aggregated_params.items()}

            return broadcast_container
        elif fl_method == "hetlora":
            broadcast_container = {"cls": {}}

            energy_ratio_info = {
                "fl_round": self.fl_round,
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
                "layers": {}
            }

            rmax = max(rank_range)

            for key, value in aggregated_params.items():
                if "lora_A" in key:
                    key_A = key
                    key_B = key.replace("lora_A", "lora_B")
                    avg_A = value
                    avg_B = aggregated_params[key_B]

                    delta_w = (avg_B @ avg_A).to(device)
                    base_name = key_A.replace(".lora_A.default.weight", "")

                    if svd_opt:
                        U, S, V = torch.svd_lowrank(delta_w, rmax, niter=svd_niter)
                        S = S.cpu()
                    else:
                        U, S, Vt = torch.linalg.svd(delta_w, full_matrices=False)
                        S = S.cpu()

                    energy_sum = torch.sum(S[:rmax] ** 2)
                    energy_ratio_info["layers"][base_name] = {}

                    for r in rank_range:
                        rank_key = f"rank_{r}"
                        broadcast_container.setdefault(rank_key, {})

                        scaling = self.compute_scaling(r, scaling_method, lora_alpha)
                        A = avg_A[:r, :]
                        B = avg_B[:, :r]

                        broadcast_container[rank_key][key_A] = A
                        broadcast_container[rank_key][key_B] = B / scaling

                        energy_rank_r = torch.sum(S[:r] ** 2)
                        energy_ratio = float(energy_rank_r / energy_sum)
                        energy_ratio_info["layers"][base_name][f"rank_{r}"] = energy_ratio

                elif "classifier" in key:
                    broadcast_container["cls"][key] = value
                elif "lora_B" in key:
                    continue
                else:
                    raise ValueError(f"Invalid key in aggregated_params: {key}.")

            energy_ratio_path = os.path.join(self.output_dir, "energy_ratio.json")
            self.save_info(energy_ratio_path, energy_ratio_info)
            print(f"[LOG] Energy ratio information is saved at {energy_ratio_path}")

            return broadcast_container
        elif fl_method == "flora":
            broadcast_container = {name: param.detach().clone() for name, param in aggregated_params.items()}
            energy_ratio_info = {
                "fl_round": self.fl_round,
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
                "layers": {}
            }

            rmax = max(rank_range)

            for key, value in aggregated_params.items():
                if "lora_A" in key:
                    key_A = key
                    key_B = key.replace("lora_A", "lora_B")
                    avg_A = value
                    avg_B = aggregated_params[key_B]

                    # Calculate delta_w and compute SVD for energy ratio
                    delta_w = (avg_B @ avg_A).to(device)
                    base_name = key_A.replace(".lora_A.default.weight", "")

                    if svd_opt:
                        U, S, V = torch.svd_lowrank(delta_w, rmax, niter=svd_niter)
                        S = S.cpu()
                    else:
                        U, S, Vt = torch.linalg.svd(delta_w, full_matrices=False)
                        S = S.cpu()

                    energy_sum = torch.sum(S[:rmax] ** 2)
                    energy_ratio_info["layers"][base_name] = {}

                    for r in rank_range:
                        # Calculate energy ratio for this rank
                        energy_rank_r = torch.sum(S[:r] ** 2)
                        energy_ratio = float(energy_rank_r / energy_sum)
                        energy_ratio_info["layers"][base_name][f"rank_{r}"] = energy_ratio

                elif "lora_B" in key:
                    continue
                elif "classifier" in key:
                    continue

            # Save energy ratio information
            energy_ratio_path = os.path.join(self.output_dir, "energy_ratio.json")
            self.save_info(energy_ratio_path, energy_ratio_info)
            print(f"[LOG] Energy ratio information is saved at {energy_ratio_path}")

            return broadcast_container
        elif fl_method in ["flexlora", "raflora"]:
            start_time = time.time()
            broadcast_container = {"cls": {}}

            energy_ratio_info = {
                "fl_round": self.fl_round,
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
                "layers": {}
            }

            rmax = max(rank_range)

            for key, value in aggregated_params.items():
                if "delta_w" in key:
                    value = value.to(device)
                    base_name = key.replace(".delta_w.default.weight", "")

                    if svd_opt:
                        U, S, V = torch.svd_lowrank(value, rmax, niter=svd_niter)
                        U, S, Vt = U.cpu(), S.cpu(), V.T.cpu()
                    else:
                        U, S, Vt = torch.linalg.svd(value, full_matrices=False)
                        U, S, Vt = U.cpu(), S.cpu(), Vt.cpu()

                    energy_sum = torch.sum(S[:rmax] ** 2)
                    energy_ratio_info["layers"][base_name] = {}

                    for r in rank_range:
                        rank_key = f"rank_{r}"
                        broadcast_container.setdefault(rank_key, {})

                        key_A = f"{base_name}.lora_A.default.weight"
                        key_B = f"{base_name}.lora_B.default.weight"

                        scaling = self.compute_scaling(r, scaling_method, lora_alpha)
                        A = Vt[:r, :]
                        B = U[:, :r] @ torch.diag(S[:r])

                        broadcast_container[rank_key][key_A] = A
                        broadcast_container[rank_key][key_B] = B / scaling

                        energy_rank_r = torch.sum(S[:r] ** 2)
                        energy_ratio = float(energy_rank_r / energy_sum)
                        energy_ratio_info["layers"][base_name][f"rank_{r}"] = energy_ratio

                elif "classifier" in key:
                    broadcast_container["cls"][key] = value
                else:
                    raise ValueError(f"Invalid key in aggregated_params: {key}.")

            energy_ratio_path = os.path.join(self.output_dir, "energy_ratio.json")
            self.save_info(energy_ratio_path, energy_ratio_info)
            print(f"[LOG] Energy ratio information is saved at {energy_ratio_path}")

            end_time = time.time()
            print(f"\n[LOG] SVD total running time: {end_time - start_time:.4f} seconds")
            print(f"[LOG] LoRA params are updated in broadcast container.")

            return broadcast_container