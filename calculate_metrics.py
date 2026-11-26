import argparse
from pathlib import Path

import soundfile as sf
import torch
from tqdm.auto import tqdm

from src.metrics import PESQ, STOI, SDRi, SI_SNRi
from src.metrics.tracker import MetricTracker


def calculate_metrics(
    mix_dir: Path,
    predictions_dir: Path,
    s1_dir: Path | None = None,
    s2_dir: Path | None = None,
) -> dict:
    s1_dir = s1_dir if s1_dir is not None else mix_dir.parent / "s1"
    s2_dir = s2_dir if s2_dir is not None else mix_dir.parent / "s2"
    for directory in (
        mix_dir,
        s1_dir,
        s2_dir,
        predictions_dir / "s1_predictions",
        predictions_dir / "s2_predictions",
    ):
        if not directory.is_dir():
            raise NotADirectoryError(directory)

    mixes = sorted(
        path
        for path in mix_dir.iterdir()
        if path.is_file() and path.suffix.lower() in {".wav", ".flac", ".mp3", ".m4a"}
    )

    tracker = MetricTracker(["SI_SNRi", "SDRi", "PESQ", "STOI"], [])
    with torch.inference_mode():
        for mix_path in tqdm(mixes, desc="Metrics"):
            paths = {
                "mix": mix_path,
                "s1": s1_dir / mix_path.name,
                "s2": s2_dir / mix_path.name,
                "prediction1": predictions_dir
                / "s1_predictions"
                / f"{mix_path.stem}.wav",
                "prediction2": predictions_dir
                / "s2_predictions"
                / f"{mix_path.stem}.wav",
            }
            batch = {}
            sample_rates = set()
            lengths = set()
            for key, path in paths.items():
                if not path.is_file():
                    raise FileNotFoundError(path)
                audio, sample_rate = sf.read(path, dtype="float32", always_2d=True)
                tensor = torch.from_numpy(audio[:, 0].copy())
                batch[key] = tensor[None, None, :]
                batch[f"{key}_length"] = torch.tensor([tensor.numel()])
                sample_rates.add(sample_rate)
                lengths.add(tensor.numel())
            if len(sample_rates) != 1 or len(lengths) != 1:
                raise ValueError(
                    f"Sample rates and lengths must match for {mix_path.name}"
                )
            sample_rate = sample_rates.pop()
            if sample_rate not in {8000, 16000}:
                raise ValueError(f"PESQ requires 8000 or 16000 Hz, got {sample_rate}")
            metrics = (
                SI_SNRi(),
                SDRi(filter_length=512, zero_mean=False),
                PESQ(
                    sample_rate=sample_rate, mode="wb" if sample_rate == 16000 else "nb"
                ),
                STOI(sample_rate=sample_rate, extended=False),
            )
            for metric in metrics:
                tracker.update_by_type(
                    metric.avg_type(), metric.name, **metric(**batch)
                )
    return tracker.result()


def main():
    parser = argparse.ArgumentParser(description="Evaluate saved AVSS predictions")
    parser.add_argument("--mix-dir", type=Path, required=True)
    parser.add_argument("--predictions-dir", type=Path, required=True)
    parser.add_argument("--s1-dir", type=Path)
    parser.add_argument("--s2-dir", type=Path)
    args = parser.parse_args()
    for name, value in calculate_metrics(
        args.mix_dir, args.predictions_dir, args.s1_dir, args.s2_dir
    ).items():
        print(f"{name}: {value:.6f}")


if __name__ == "__main__":
    main()
