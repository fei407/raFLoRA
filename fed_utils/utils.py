import numpy as np, hashlib

def client_selection(total_clients, participation_frac, base_seed, round_id):
    mix_str = f"{base_seed}-{round_id}".encode()
    mixed_seed = int(hashlib.sha256(mix_str).hexdigest(), 16) % (2**32)

    rng = np.random.default_rng(mixed_seed)
    num_selected = max(int(participation_frac * total_clients), 1)
    selected_clients = rng.choice(np.arange(total_clients), num_selected, replace=False)

    return set(map(int, selected_clients))


def upload_params(local_model, fl_method, train_loss, num_samples):
    filtered_params = {}
    if fl_method == "fedfft":
        for name, param in local_model.named_parameters():
            filtered_params[name] = param.detach().clone()
    elif fl_method in ["fedit", "hetlora", "flora", "flexlora", "raflora"]:
        for name, param in local_model.named_parameters():
            if "lora_" in name or "classifier" in name:
                filtered_params[name] = param.detach().clone()

    if not filtered_params:
        raise ValueError(
            f"ERROR: No parameters uploaded! fl_method={fl_method}, model might not have trainable parameters.")

    return {"params": filtered_params, "num_samples": num_samples, "train_loss": train_loss}


def download_params(broadcast_container, fl_method, r):
    filtered_params = {}
    if fl_method in ["fedfft", "fedit", "flora"]:
        filtered_params = {k: v.detach().clone() for k, v in broadcast_container.items()}
    elif fl_method in ["hetlora", "flexlora", "raflora"]:
        rank_key = f"rank_{r}"
        if rank_key not in broadcast_container:
            available_ranks = [k for k in broadcast_container.keys() if k.startswith('rank_')]
            raise KeyError(f"ERROR: {rank_key} not found in broadcast_container. Available: {available_ranks}")

        for k, v in broadcast_container[rank_key].items():
            filtered_params[k] = v.detach().clone()

        if "cls" in broadcast_container:
            for k, v in broadcast_container["cls"].items():
                filtered_params[k] = v.detach().clone()

    if not filtered_params:
        raise ValueError(
            f"ERROR: No parameters downloaded! fl_method={fl_method}, rank={r}, broadcast_container might be misconfigured.")

    return filtered_params


def compute_communication_byte(comm_params):
    total_byte = 0
    for name, param in comm_params.items():
        if "classifier" in name:
            continue
        param_byte = param.numel() * param.element_size()
        total_byte += param_byte

    return total_byte