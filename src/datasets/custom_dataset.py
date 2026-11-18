from pathlib import Path
from typing import Literal, Optional

from src.datasets.base_dataset import BaseDataset
from src.datasets.common import IndexType
from src.transforms.common import Transform


class CustomDataset(BaseDataset):
    def __init__(
        self,
        audio_dir: str | Path,
        mouths_dir: str | Path,
        has_ground_truth: bool,
        shuffle_index: bool = False,
        instance_transforms: Optional[dict[str, Transform]] = None,
        max_audio_length: Optional[int | float] = None,
        size_limit: Optional[int] = None,
        target_sr: int = 16000,
    ):
        self._has_ground_truth = has_ground_truth
        audio_dir = Path(audio_dir)
        mouths_dir = Path(mouths_dir)
        for directory in (audio_dir / "mix", mouths_dir):
            if not directory.is_dir():
                raise NotADirectoryError(directory)

        index: IndexType = []
        for mix_path in sorted((audio_dir / "mix").iterdir()):
            if not mix_path.is_file() or mix_path.suffix.lower() not in {
                ".wav",
                ".flac",
                ".mp3",
                ".m4a",
            }:
                continue
            ids = mix_path.stem.split("_")
            if len(ids) != 2 or not all(ids):
                raise ValueError(f"Expected id1_id2 audio filename: {mix_path}")
            id1, id2 = ids
            entry = {
                "id1": id1,
                "id2": id2,
                "mix_path": mix_path,
                "mouth1_path": mouths_dir / f"{id1}.npz",
                "mouth2_path": mouths_dir / f"{id2}.npz",
            }
            if has_ground_truth:
                entry["s1_path"] = audio_dir / "s1" / mix_path.name
                entry["s2_path"] = audio_dir / "s2" / mix_path.name
            for key, path in entry.items():
                if key.endswith("_path") and not path.is_file():
                    raise FileNotFoundError(path)
            index.append(entry)

        super().__init__(
            index=index,
            target_sr=target_sr,
            size_limit=size_limit,
            max_audio_length=max_audio_length,
            shuffle_index=shuffle_index,
            instance_transforms=instance_transforms,
        )

    def has_ground_truth(self) -> bool:
        return self._has_ground_truth


class DlaDataset(CustomDataset):
    def __init__(
        self,
        dataset_dir: str | Path,
        split: Literal["train", "val", "test"],
        shuffle_index: bool = False,
        instance_transforms: Optional[dict[str, Transform]] = None,
        max_audio_length: Optional[int | float] = None,
        size_limit: Optional[int] = None,
        target_sr: int = 16000,
    ):
        if split not in {"train", "val", "test"}:
            raise ValueError(f"Expected train, val or test split, got {split!r}")
        dataset_dir = Path(dataset_dir)
        super().__init__(
            audio_dir=dataset_dir / "audio" / split,
            mouths_dir=dataset_dir / "mouths",
            has_ground_truth=split != "test",
            shuffle_index=shuffle_index,
            instance_transforms=instance_transforms,
            max_audio_length=max_audio_length,
            size_limit=size_limit,
            target_sr=target_sr,
        )
