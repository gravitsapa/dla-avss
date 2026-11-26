from pathlib import Path
from typing import Literal, Optional

from src.datasets.base_dataset import BaseDataset
from src.transforms.common import Transform


class CustomDirDataset(BaseDataset):
    def __init__(
        self,
        dataset_dir: str | Path,
        shuffle_index: bool = False,
        instance_transforms: Optional[dict[str, Transform]] = None,
        max_audio_length: Optional[int | float] = None,
        size_limit: Optional[int] = None,
        target_sr: int = 16000,
        use_index: bool = True,
        load_mouths: bool = True,
        rebuild_mix: bool = False,
    ):
        dataset_dir = Path(dataset_dir)
        audio_dir = dataset_dir / "audio"
        if not audio_dir.is_dir():
            raise ValueError(f"{audio_dir} is not a directory")
        mouths_dir = dataset_dir / "mouths"
        if not mouths_dir.is_dir():
            raise ValueError(f"{mouths_dir} is not a directory")

        s1_dir = audio_dir / "s1"
        s2_dir = audio_dir / "s2"
        has_ground_truth = s1_dir.is_dir() and s2_dir.is_dir()

        super().__init__(
            audio_dir=audio_dir,
            mouths_dir=mouths_dir,
            has_ground_truth=has_ground_truth,
            shuffle_index=shuffle_index,
            instance_transforms=instance_transforms,
            max_audio_length=max_audio_length,
            size_limit=size_limit,
            target_sr=target_sr,
            use_index=use_index,
            load_mouths=load_mouths,
            rebuild_mix=rebuild_mix,
        )


class DlaDataset(BaseDataset):
    def __init__(
        self,
        dataset_dir: str | Path,
        split: Literal["train", "val", "test"],
        shuffle_index: bool = False,
        instance_transforms: Optional[dict[str, Transform]] = None,
        max_audio_length: Optional[int | float] = None,
        size_limit: Optional[int] = None,
        target_sr: int = 16000,
        use_index: bool = True,
        load_mouths: bool = True,
        rebuild_mix: bool = False,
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
            use_index=use_index,
            load_mouths=load_mouths,
            rebuild_mix=rebuild_mix,
        )
