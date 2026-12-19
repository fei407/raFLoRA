import numpy as np
from collections import defaultdict
from flwr_datasets.partitioner import Partitioner
import datasets

class PathologicalPartitioner(Partitioner):
    """
    Pathological Non-IID Partitioner with Dirichlet distribution.
    Each client gets exactly n_class_per_client classes.
    """

    def __init__(
            self,
            num_partitions: int,
            partition_by: str,
            n_class_per_client: int = 10,
            alpha: float = 1.0,
            partition_mode: str = "dir",  # 'dir' or 'uni'
            min_partition_size: int = 10,
            shuffle: bool = True,
            seed: int = 42,
    ):
        super().__init__()
        self._num_partitions = num_partitions
        self._partition_by = partition_by
        self._n_class_per_client = n_class_per_client
        self._alpha = alpha
        self._partition_mode = partition_mode
        self._min_partition_size = min_partition_size
        self._shuffle = shuffle
        self._seed = seed
        self._rng = np.random.default_rng(seed=seed)

        self._partition_id_to_indices = {}
        self._partition_id_to_indices_determined = False

    def load_partition(self, partition_id: int) -> datasets.Dataset:
        self._determine_partition_id_to_indices_if_needed()
        return self.dataset.select(self._partition_id_to_indices[partition_id])

    @property
    def num_partitions(self) -> int:
        return self._num_partitions

    def _determine_partition_id_to_indices_if_needed(self):
        if self._partition_id_to_indices_determined:
            return

        # Get labels
        labels = np.array(self.dataset[self._partition_by])
        unique_classes = np.unique(labels)
        n_classes = len(unique_classes)

        print(f"Total classes: {n_classes}, Classes per client: {self._n_class_per_client}")

        # Build class to indices mapping
        class_to_indices = defaultdict(list)
        for idx, label in enumerate(labels):
            class_to_indices[label].append(idx)

        # Assign classes to clients
        user_to_classes = self._assign_classes_to_clients(unique_classes)

        # Assign samples to clients based on their classes
        idx_by_user = [[] for _ in range(self._num_partitions)]

        for class_id in unique_classes:
            indices_of_class = class_to_indices[class_id]
            clients_with_class = user_to_classes[class_id]

            n_samples = len(indices_of_class)
            n_clients = len(clients_with_class)

            # Shuffle indices
            self._rng.shuffle(indices_of_class)

            # Determine how to split samples among clients
            if self._partition_mode == "dir":
                # Dirichlet distribution
                proportions = self._rng.dirichlet(np.repeat(self._alpha, n_clients))
                proportions = (proportions * n_samples).astype(int)
                # Ensure sum equals n_samples
                proportions[-1] = n_samples - proportions[:-1].sum()
            elif self._partition_mode == "uni":
                # Uniform distribution
                samples_per_client = n_samples // n_clients
                proportions = np.full(n_clients, samples_per_client)
                proportions[-1] = n_samples - proportions[:-1].sum()
            else:
                raise ValueError(f"Unknown partition_mode: {self._partition_mode}")

            # Assign samples
            start_idx = 0
            for client_id, n_sample in zip(clients_with_class, proportions):
                end_idx = start_idx + n_sample
                idx_by_user[client_id].extend(indices_of_class[start_idx:end_idx])
                start_idx = end_idx

        # Shuffle each client's data
        if self._shuffle:
            for indices in idx_by_user:
                self._rng.shuffle(indices)

        # Check minimum partition size
        min_size = min(len(indices) for indices in idx_by_user)
        if min_size < self._min_partition_size:
            print(f"Warning: Minimum partition size ({min_size}) is less than required ({self._min_partition_size})")

        # Print statistics
        print(f"Train split size: {[len(idxs) for idxs in idx_by_user]}")
        for i, indices in enumerate(idx_by_user):
            client_labels = labels[indices]
            unique_labels = np.unique(client_labels)
            print(f"Client {i}: {len(indices)} samples, classes: {unique_labels.tolist()}")

        self._partition_id_to_indices = {i: indices for i, indices in enumerate(idx_by_user)}
        self._partition_id_to_indices_determined = True

    def _assign_classes_to_clients(self, unique_classes):
        """Assign classes to clients, ensuring each client gets exactly n_class_per_client classes."""
        n_classes = len(unique_classes)
        user_to_classes = defaultdict(list)

        # Shuffle classes
        shuffled_classes = unique_classes.copy()
        self._rng.shuffle(shuffled_classes)

        # Create a list to track which classes are assigned to which clients
        class_idx = 0
        for client_id in range(self._num_partitions):
            assigned_classes = []
            for _ in range(self._n_class_per_client):
                assigned_classes.append(shuffled_classes[class_idx % n_classes])
                class_idx += 1

            # Record which clients have which classes
            for class_id in assigned_classes:
                user_to_classes[class_id].append(client_id)

        return user_to_classes