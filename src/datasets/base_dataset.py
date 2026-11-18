import logging
import random
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import soundfile as sf
import torch
import torchaudio
from torch.utils.data import Dataset

from src.datasets.common import IndexType, SampleType
from src.transforms.common import Transform

logger = logging.getLogger(__name__)


class BaseDataset(Dataset, ABC):
    """
    Base class for the datasets.

    Given a proper index (list[dict]), allows to process different datasets
    for the same task in the identical manner. Therefore, to work with
    several datasets, the user only have to define index in a nested class.
    """

    def __init__(
        self,
        index: IndexType,
        target_sr: int = 16000,
        size_limit: Optional[int] = None,
        max_audio_length: Optional[int | float] = None,
        shuffle_index: bool = False,
        instance_transforms: Optional[dict[str, Transform]] = None,
    ):
        self._validate_index(index)
        self._add_lengths_to_index(index, target_sr)

        index = self._filter_records_from_dataset(
            index,
            max_audio_length,
        )
        index = self._shuffle_and_limit_index(index, size_limit, shuffle_index)
        if not shuffle_index:
            index = self._sort_index(index)

        self._index: list[dict] = index

        self.target_sr = target_sr
        self.instance_transforms = instance_transforms

    @abstractmethod
    def has_ground_truth(self) -> bool:
        raise NotImplementedError()

    def __getitem__(self, ind: int):
        data_dict = self._index[ind]
        sample = {}

        sample["sample_rate"] = self.target_sr
        sample["id1"] = data_dict["id1"]
        sample["id2"] = data_dict["id2"]
        sample["mix_original"] = self._load_audio(data_dict["mix_path"])
        sample["mix"] = sample["mix_original"].detach().clone()
        sample = self._preprocess_data(sample, "mix")

        sample["mix_spectrogram"] = self._get_spectrogram(sample["mix"])
        sample = self._preprocess_data(sample, "mix_spectrogram")

        sample["mouth1"] = self._load_mouth(data_dict["mouth1_path"])
        sample["mouth2"] = self._load_mouth(data_dict["mouth2_path"])

        if self.has_ground_truth():
            for speaker in ["1", "2"]:
                sample[f"s{speaker}_original"] = self._load_audio(
                    data_dict[f"s{speaker}_path"]
                )
                sample[f"s{speaker}"] = sample[f"s{speaker}_original"].detach().clone()
                sample = self._preprocess_data(sample, f"s{speaker}")

                sample[f"s{speaker}_spectrogram"] = self._get_spectrogram(
                    sample[f"s{speaker}"]
                )
                sample = self._preprocess_data(sample, f"s{speaker}_spectrogram")

        return sample

    def __len__(self):
        """
        Get length of the dataset (length of the index).
        """
        return len(self._index)

    def _load_mouth(
        self,
        path: Path | str,
    ) -> torch.Tensor:
        with np.load(path) as archive:
            frames = archive["data"]

            return torch.from_numpy(frames)

    def _load_audio(
        self,
        path: Path | str,
    ) -> torch.Tensor:
        audio_tensor, sr = torchaudio.load(path)
        audio_tensor = audio_tensor[0:1, :]
        target_sr = self.target_sr
        if sr != target_sr:
            audio_tensor = torchaudio.functional.resample(audio_tensor, sr, target_sr)
        return audio_tensor

    def _get_spectrogram(
        self,
        audio: torch.Tensor,
    ):
        assert self.instance_transforms is not None
        return self.instance_transforms["get_spectrogram"](audio)

    def _preprocess_data(
        self, sample: SampleType, allowed_to_preprocess: str | Iterable[str]
    ):
        if isinstance(allowed_to_preprocess, str):
            allowed_to_preprocess = (allowed_to_preprocess,)

        if self.instance_transforms is not None:
            for transform_name in self.instance_transforms.keys():
                if transform_name == "get_spectrogram":
                    continue  # skip special key
                if transform_name not in allowed_to_preprocess:
                    continue

                sample[transform_name] = self.instance_transforms[transform_name](
                    sample[transform_name]
                )
        return sample

    @staticmethod
    def _filter_records_from_dataset(
        index: IndexType,
        max_audio_length: Optional[int | float],
    ) -> list:
        initial_size = len(index)
        if max_audio_length is not None:
            exceeds_audio_length = (
                np.array([el["audio_len"] for el in index]) >= max_audio_length
            )
            _total = exceeds_audio_length.sum()
            logger.info(
                f"{_total} ({_total / initial_size: .1%}) records are longer then "
                f"{max_audio_length} seconds. Excluding them."
            )
        else:
            exceeds_audio_length = False

        if max_audio_length is not None and exceeds_audio_length.any():
            _total = exceeds_audio_length.sum()
            index = [
                el for el, exclude in zip(index, exceeds_audio_length) if not exclude
            ]
            logger.info(
                f"Filtered {_total} ({_total / initial_size: .1%}) records from dataset"
            )

        return index

    @staticmethod
    def _validate_audio(
        audio_path: Path | str,
    ):
        audio_path = Path(audio_path)
        if not audio_path.is_file() or audio_path.suffix.lower() not in {
            ".mp3",
            ".wav",
            ".flac",
            ".m4a",
        }:
            raise ValueError(f"audio path {audio_path} is incorrect")

    @staticmethod
    def _get_audio_info(
        audio_path: Path | str,
    ):
        info = sf.info(str(audio_path))
        return info

    def _add_lengths_to_index(
        self,
        index: IndexType,
        target_sr: int,
    ):
        for entry in index:
            audio_paths = ["mix_path"]
            if self.has_ground_truth():
                target_paths = [
                    "s1_path",
                    "s2_path",
                ]
                audio_paths += target_paths

            all_frames = set()
            all_samplerates = set()

            for audio_path in audio_paths:
                self._validate_audio(entry[audio_path])
                info = self._get_audio_info(entry[audio_path])

                all_frames.add(info.frames)
                all_samplerates.add(info.samplerate)

            if len(all_frames) != 1:
                raise ValueError(
                    "All audios in each dataset item must have same length"
                )
            if len(all_samplerates) != 1:
                raise ValueError(
                    "All audios in each dataset item must have same samplerate"
                )

            frames = all_frames.pop()
            entry_samplerate = all_samplerates.pop()
            if entry_samplerate != target_sr:
                raise ValueError(
                    f"Target samplerate is {target_sr} but item has {entry_samplerate}"
                )

            entry["audio_frames"] = frames
            entry["audio_len"] = frames / target_sr

    def _validate_index(
        self,
        index: IndexType,
    ):
        for entry in index:
            essential_fields = [
                "id1",
                "id2",
                "mix_path",
                "mouth1_path",
                "mouth2_path",
            ]
            if self.has_ground_truth():
                target_paths = [
                    "s1_path",
                    "s2_path",
                ]
                essential_fields += target_paths

            for essential_field in essential_fields:
                if essential_field not in entry:
                    raise ValueError(
                        f"'{essential_field}' must be in each dataset item"
                    )

    @staticmethod
    def _sort_index(index: IndexType):
        return sorted(index, key=lambda x: x["audio_len"])

    @staticmethod
    def _shuffle_and_limit_index(
        index: IndexType, size_limit: Optional[int], shuffle_index: bool
    ):
        if shuffle_index:
            random.seed(42)
            random.shuffle(index)

        if size_limit is not None:
            index = index[:size_limit]
        return index
