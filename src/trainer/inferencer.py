import logging
from pathlib import Path
from typing import Callable, Iterable, Optional

import soundfile as sf
import torch
from omegaconf.dictconfig import DictConfig
from tqdm.auto import tqdm

from src.metrics.base_metric import BaseMetric
from src.metrics.tracker import MetricTracker
from src.trainer.base_trainer import BaseTrainer


class Inferencer(BaseTrainer):
    def __init__(
        self,
        model: torch.nn.Module,
        config: DictConfig,
        device: torch.device | str,
        dataloaders: dict[str, torch.utils.data.DataLoader],
        save_path: Optional[Path],
        logger: logging.Logger,
        metrics: dict[str, Iterable[BaseMetric]],
        batch_transforms: dict[str, Callable],
        skip_model_load: bool = False,
    ):
        if not skip_model_load and config.trainer.get("from_pretrained") is None:
            raise ValueError("Provide checkpoint or set skip_model_load=True")

        self.config = config
        self.cfg_trainer = self.config.trainer

        self.device = device
        self.logger = logger

        self.model = model
        self.batch_transforms = batch_transforms

        self.evaluation_dataloaders = {k: v for k, v in dataloaders.items()}

        self.save_path = save_path

        self.metrics = metrics
        self.evaluation_metrics = MetricTracker(
            [m.name for m in self.metrics["inference"] if m.avg_type() == "mean"],
            sum_keys=[
                m.name for m in self.metrics["inference"] if m.avg_type() == "sum"
            ],
        )

        if not skip_model_load:
            if self.cfg_trainer.get("load_pretrained_optimizer", False):
                raise ValueError("Benchmark does not load optimizer state")
            self._from_pretrained(config.trainer.get("from_pretrained"))

    def run_inference(self):
        part_logs = {}
        for part, dataloader in self.evaluation_dataloaders.items():
            logs = self._inference_part(part, dataloader)
            part_logs[part] = logs

            for key, value in logs.items():
                self.logger.info("%s/%s: %.6f", part, key, value)

        return part_logs

    def process_batch(
        self,
        batch: dict,
        metrics: MetricTracker,
        part: str,
    ):
        batch = self.move_batch_to_device(batch)
        batch = self.transform_batch(batch)

        metric_funcs = self.metrics["inference"]

        outputs = self.model(**batch)
        if self.cfg_trainer.get("clip_predictions", True):
            outputs["prediction1"] = torch.clip(outputs["prediction1"], -1, 1)
            outputs["prediction2"] = torch.clip(outputs["prediction2"], -1, 1)
        batch.update(outputs)

        for met in metric_funcs:
            if (
                met.needs_ground_true()
                and not self.evaluation_dataloaders[part].dataset.has_ground_truth()
            ):
                continue
            metrics.update_by_type(met.avg_type(), met.name, **met(**batch))

        return batch

    def _inference_part(
        self,
        part: str,
        dataloader: torch.utils.data.DataLoader,
    ):
        self.is_train = False
        self.model.eval()
        has_ground_truth = dataloader.dataset.has_ground_truth()

        self.evaluation_metrics.reset()

        if self.save_path is not None:
            predictions1_dir = self.save_path / part / "s1_predictions"
            predictions1_dir.mkdir(parents=True, exist_ok=True)
            predictions2_dir = self.save_path / part / "s2_predictions"
            predictions2_dir.mkdir(parents=True, exist_ok=True)

        with torch.inference_mode():
            for batch in tqdm(
                dataloader,
                desc=part,
                total=len(dataloader),
            ):
                batch = self.process_batch(
                    batch=batch,
                    part=part,
                    metrics=self.evaluation_metrics,
                )

                if self.save_path is not None:
                    mix_names = [
                        f"{id1}_{id2}"
                        for id1, id2 in zip(batch["id1"], batch["id2"], strict=True)
                    ]

                    predictions1 = [
                        prediction.detach().cpu()[0, :length].numpy()
                        for prediction, length in zip(
                            batch["prediction1"],
                            batch["mix_length"],
                        )
                    ]
                    predictions2 = [
                        prediction.detach().cpu()[0, :length].numpy()
                        for prediction, length in zip(
                            batch["prediction2"],
                            batch["mix_length"],
                        )
                    ]

                    sample_rate = batch["sample_rate"]

                    for mix_name, prediction1, prediction2 in zip(
                        mix_names,
                        predictions1,
                        predictions2,
                        strict=True,
                    ):
                        sf.write(
                            predictions1_dir / f"{mix_name}.wav",
                            prediction1.clip(-1, 1),
                            samplerate=sample_rate,
                        )
                        sf.write(
                            predictions2_dir / f"{mix_name}.wav",
                            prediction2.clip(-1, 1),
                            samplerate=sample_rate,
                        )

        logs = self.evaluation_metrics.result()
        if not has_ground_truth:
            for metric in self.metrics["inference"]:
                if metric.needs_ground_true():
                    logs.pop(metric.name, None)
            self.logger.info("%s: no reference transcriptions", part)
        return logs
