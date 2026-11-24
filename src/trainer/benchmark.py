import json
import logging
import os
from pathlib import Path
from statistics import mean, pstdev
from time import perf_counter

import torch
from omegaconf import DictConfig
from torch.utils.flop_counter import FlopCounterMode
from tqdm.auto import tqdm

from src.trainer.base_trainer import BaseTrainer


class Benchmark(BaseTrainer):
    def __init__(
        self,
        model: torch.nn.Module,
        config: DictConfig,
        device: torch.device | str,
        dataloaders: dict[str, torch.utils.data.DataLoader],
        save_path: Path,
        logger: logging.Logger,
        batch_transforms: dict,
        skip_model_load: bool = False,
    ):
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("CUDA is required to measure GPU inference memory")
        self.config = config
        self.cfg_trainer = config.trainer
        self.logger = logger
        self.model = model.to(self.device)
        self.dataloaders = dataloaders
        self.save_path = Path(save_path)
        self.batch_transforms = batch_transforms
        self.is_train = False
        self.warmup_steps = config.benchmark.warmup_steps

        if not skip_model_load:
            if self.cfg_trainer.get("from_pretrained") is None:
                raise ValueError("Provide from_pretrained or set skip_model_load=True")
            if self.cfg_trainer.get("load_pretrained_optimizer", False):
                raise ValueError("Benchmark does not load optimizer state")
            self._from_pretrained(self.cfg_trainer.from_pretrained)

    @torch.inference_mode()
    def run(self) -> dict:
        self.model.eval()
        self.save_path.mkdir(parents=True, exist_ok=True)
        weights_path = self.save_path / "model_weights.pth"
        torch.save(
            {key: value.cpu() for key, value in self.model.state_dict().items()},
            weights_path,
        )
        result = {
            "parameters": sum(p.numel() for p in self.model.parameters()),
            "trainable_parameters": sum(
                p.numel() for p in self.model.parameters() if p.requires_grad
            ),
            "model_size_bytes": weights_path.stat().st_size,
            "gpu": torch.cuda.get_device_name(self.device),
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "warmup_steps": self.warmup_steps,
            "partitions": {},
        }
        for part, loader in self.dataloaders.items():
            if loader.batch_size != 1:
                raise ValueError("Benchmark requires batch_size=1")
            records = []
            for batch in tqdm(loader, desc=f"benchmark/{part}"):
                batch = BaseTrainer.move_batch_to_device(self, batch)
                batch = BaseTrainer.transform_batch(self, batch)
                if not records:
                    for _ in range(self.warmup_steps):
                        output = self.model(**batch)
                        del output
                torch.cuda.synchronize(self.device)
                torch.cuda.reset_peak_memory_stats(self.device)
                start = perf_counter()
                output = self.model(**batch)
                torch.cuda.synchronize(self.device)
                elapsed = perf_counter() - start
                peak = torch.cuda.max_memory_allocated(self.device)
                del output
                with FlopCounterMode(display=False) as counter:
                    output = self.model(**batch)
                del output
                record = {
                    "id": f"{batch['id1'][0]}_{batch['id2'][0]}",
                    "audio_seconds": int(batch["mix_length"][0])
                    / int(batch["sample_rate"]),
                    "forward_seconds": elapsed,
                    "peak_gpu_bytes": peak,
                    "flops": counter.get_total_flops(),
                }
                records.append(record)
                del batch

            times = [r["forward_seconds"] for r in records]
            result["partitions"][part] = {
                "mean_forward_seconds": mean(times),
                "std_forward_seconds": pstdev(times),
                "max_peak_gpu_bytes": max(r["peak_gpu_bytes"] for r in records),
                "mean_flops": mean(r["flops"] for r in records),
                "records": records,
            }
        with (self.save_path / "benchmark.json").open("w", encoding="utf-8") as file:
            json.dump(result, file, indent=2)
        self.logger.info("Benchmark saved to %s", self.save_path / "benchmark.json")
        return result
