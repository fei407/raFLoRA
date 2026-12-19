import torch
from transformers import Trainer

class GeneralClient:
    def __init__(self, client_id):
        self.client_id = client_id

    def load_params(self, local_model, comm_params, fl_method):
        if fl_method == "flora":
            param_dict = dict(local_model.named_parameters())
            unexpected_keys = []
            loaded_keys = []

            for name, tensor in comm_params.items():
                if name not in param_dict:
                    unexpected_keys.append(name)
                    continue

                target_param = param_dict[name]
                device = target_param.device

                module_path, param_name = name.rsplit(".", 1)
                module = local_model.get_submodule(module_path)
                new_param = torch.nn.Parameter(tensor.to(device), requires_grad=target_param.requires_grad)
                setattr(module, param_name, new_param)
                loaded_keys.append(name)

            if unexpected_keys:
                print(f"[Warning]: {len(unexpected_keys)} keys not found")
            return local_model
        else:
            missing_keys, unexpected_keys = local_model.load_state_dict(comm_params, strict=False)
            if unexpected_keys:
                print(f"[Warning]: {unexpected_keys} is in comm_params, but can't be found in local_model!")
            return local_model

    def train(self, local_model, local_dataset, training_args, data_collator=None):

        trainer = Trainer(
            model=local_model,
            args=training_args,
            train_dataset=local_dataset,
            data_collator=data_collator,
        )

        torch.cuda.reset_peak_memory_stats()
        train_results = trainer.train()
        peak_memory_usage = torch.cuda.max_memory_allocated() / 1024 ** 3

        train_samples_per_second = train_results.metrics["train_samples_per_second"]
        train_loss = train_results.metrics["train_loss"]

        return local_model, train_loss, peak_memory_usage, train_samples_per_second