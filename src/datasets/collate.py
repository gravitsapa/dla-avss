import torch
import torch.nn.functional as F

from src.datasets.common import IndexType


def _pad_tensor(
    dataset_items: IndexType,
    key: str,
    pad_dim: int = -1,
    batch_dim: int = 0,
    pad_value: float = 0.0,
) -> dict:
    max_len = max(item[key].shape[pad_dim] for item in dataset_items)

    tensors = []

    for item in dataset_items:
        tensor = torch.movedim(item[key], pad_dim, -1)
        tensor = F.pad(tensor, pad=(0, max_len - tensor.shape[-1]), value=pad_value)
        tensor = torch.movedim(tensor, -1, pad_dim)
        tensors.append(tensor)

    original_lengths = [item[key].shape[pad_dim] for item in dataset_items]

    return {
        key: torch.stack(
            tensors,
            dim=batch_dim,
        ),
        f"{key}_length": torch.tensor(original_lengths),
    }


def _collate_to_list(
    dataset_items: IndexType,
    key: str,
) -> dict:
    return {key: [item[key] for item in dataset_items]}


def _collate_same(
    dataset_items: IndexType,
    key: str,
) -> dict:
    result_item = dataset_items[0][key]

    if any(item[key] != result_item for item in dataset_items):
        raise ValueError(f"All {key} values in batch must be the same")

    return {key: result_item}


def collate_fn(
    dataset_items: IndexType,
):
    if len(dataset_items) == 0:
        return {}

    keys = set(dataset_items[0].keys())
    if any(set(item.keys()) != keys for item in dataset_items):
        raise ValueError("cannot collate items with different keys")

    batch = {}
    for key in keys:
        if key in [
            "mix_original",
            "mix",
            "mix_spectrogram",
            "mouth1",
            "mouth2",
            "s1_original",
            "s1",
            "s1_spectrogram",
            "s2_original",
            "s2",
            "s2_spectrogram",
        ]:
            pad_dim = 0 if key in ["mouth1", "mouth2"] else -1
            batch |= _pad_tensor(dataset_items, key, pad_dim)
        elif key in [
            "id1",
            "id2",
        ]:
            batch |= _collate_to_list(dataset_items, key)
        elif key == "sample_rate":
            batch |= _collate_same(dataset_items, key)
        else:
            raise ValueError(f"Unknown key {key}")

    return batch
