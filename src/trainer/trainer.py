from collections.abc import Sequence

import torch
from tqdm.auto import tqdm

from src.metrics.tracker import MetricTracker
from src.trainer.base_trainer import BaseTrainer


class Trainer(BaseTrainer):
    """
    Trainer class. Defines the logic of batch logging and processing.
    """

    def train(self):
        """
        Wrapper around training process to save model on keyboard interrupt.
        """
        try:
            self._train_process()
        except KeyboardInterrupt as e:
            self.logger.info("Saving model on keyboard interrupt")
            self._save_checkpoint(self._last_epoch, save_best=False)
            raise e

    def _train_process(self):
        """
        Full training logic:

        Training model for an epoch, evaluating it on non-train partitions,
        and monitoring the performance improvement (for early stopping
        and saving the best checkpoint).
        """
        not_improved_count = 0
        for epoch in range(self.start_epoch, self.epochs + 1):
            self._last_epoch = epoch
            result = self._train_epoch(epoch)

            # save logged information into logs dict
            logs = {"epoch": epoch}
            logs.update(result)

            # print logged information to the screen
            for key, value in logs.items():
                self.logger.info(f"    {key:15s}: {value}")

            # evaluate model performance according to configured metric,
            # save best checkpoint as model_best
            best: bool = False
            stop_process: bool = False
            if epoch % self.eval_period == 0:
                best, stop_process, not_improved_count = self._monitor_performance(
                    logs, not_improved_count
                )

            if epoch % self.save_period == 0 or best:
                self._save_checkpoint(epoch, save_best=best, only_best=True)

            if stop_process:  # early_stop
                break

    def _train_epoch(self, epoch):
        """
        Training logic for an epoch, including logging and evaluation on
        non-train partitions.

        Args:
            epoch (int): current training epoch.
        Returns:
            logs (dict): logs that contain the average loss and metric in
                this epoch.
        """
        self.is_train = True
        self.model.train()
        if torch.device(self.device).type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        self.train_metrics.reset()
        self.writer.set_step((epoch - 1) * self.epoch_len)
        self.writer.add_scalar("epoch", epoch)
        for batch_idx, batch in enumerate(
            tqdm(self.train_dataloader, desc="train", total=self.epoch_len)
        ):
            try:
                batch = self.process_batch(
                    batch,
                    metrics=self.train_metrics,
                    now_is_eval=False,
                )
            except torch.cuda.OutOfMemoryError as e:
                if self.skip_oom:
                    self.logger.warning("OOM on batch. Skipping batch.")
                    torch.cuda.empty_cache()  # free some memory
                    continue
                else:
                    raise e

            if batch["loss_is_correct"]:
                self.train_metrics.update_mean("grad_norm", self._get_grad_norm())

            # log current results
            if batch_idx % self.log_step == 0:
                self.writer.set_step((epoch - 1) * self.epoch_len + batch_idx)
                self.logger.debug(
                    "Train Epoch: {} {} Loss: {:.6f}".format(
                        epoch, self._progress(batch_idx), batch["loss"].item()
                    )
                )
                self.writer.add_scalar(
                    "learning rate", self.lr_scheduler.get_last_lr()[0]
                )
                self._log_scalars(self.train_metrics)
                # we don't want to reset train metrics at the start of every epoch
                # because we are interested in recent train metrics
                last_train_metrics = self.train_metrics.result()
                self.train_metrics.reset()
            if batch_idx + 1 >= self.epoch_len:
                break

        logs = last_train_metrics
        self.writer.set_step(epoch * self.epoch_len)
        self._log_batch(batch_idx, batch)
        logs.update(self._log_peak_gpu_memory())

        # Run val/test
        if epoch % self.eval_period == 0:
            for part, dataloader in self.evaluation_dataloaders.items():
                val_logs = self._evaluation_epoch(epoch, part, dataloader)
                logs.update(**{f"{part}_{name}": value for name, value in val_logs.items()})

        return logs

    def _evaluation_epoch(self, epoch, part, dataloader):
        """
        Evaluate model on the partition after training for an epoch.

        Args:
            epoch (int): current training epoch.
            part (str): partition to evaluate on
            dataloader (DataLoader): dataloader for the partition.
        Returns:
            logs (dict): logs that contain the information about evaluation.
        """
        self.is_train = False
        self.model.eval()
        if torch.device(self.device).type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        self.evaluation_metrics.reset()
        with torch.no_grad():
            for batch_idx, batch in tqdm(
                enumerate(dataloader),
                desc=part,
                total=len(dataloader),
            ):
                batch = self.process_batch(
                    batch,
                    metrics=self.evaluation_metrics,
                    now_is_eval=True,
                )
            self.writer.set_step(epoch * self.epoch_len, part)
            self._log_scalars(self.evaluation_metrics)
            self._log_batch(
                batch_idx, batch, part
            )  # log only the last batch during inference

        logs = self.evaluation_metrics.result()
        self.writer.set_step(epoch * self.epoch_len, part)
        logs.update(self._log_peak_gpu_memory())
        return logs

    def process_batch(
        self,
        batch: dict,
        metrics: MetricTracker,
        now_is_eval: bool,
    ) -> dict:
        """
        Run batch through the model, compute metrics, compute loss,
        and do training step (during training stage).

        The function expects that criterion aggregates all losses
        (if there are many) into a single one defined in the 'loss' key.

        Args:
            batch (dict): dict-based batch containing the data from
                the dataloader.
            metrics (MetricTracker): MetricTracker object that computes
                and aggregates the metrics. The metrics depend on the type of
                the partition (train or inference).
        Returns:
            batch (dict): dict-based batch containing the data from
                the dataloader (possibly transformed via batch transform),
                model outputs, and losses.
        """
        batch = self.move_batch_to_device(batch)
        batch = self.transform_batch(batch)  # transform batch on device -- faster

        batch_size = len(batch["mix"])

        metric_funcs = self.metrics["inference"]
        if self.is_train:
            metric_funcs = self.metrics["train"]
            self.optimizer.zero_grad()

        outputs = self.model(**batch)
        batch.update(outputs)

        all_losses = self.criterion(**batch)
        batch.update(all_losses)

        loss_is_correct = bool(torch.isfinite(batch["loss"]).item())
        batch["loss_is_correct"] = loss_is_correct

        if self.is_train and loss_is_correct:
            batch["loss"].backward()  # sum of all losses is always called loss
            self._clip_grad_norm()
            self.optimizer.step()
            self.lr_scheduler.step()

        if loss_is_correct:
            for loss_name in self.config.writer.loss_names:
                metrics.update_mean(
                    loss_name, batch[loss_name].item() * batch_size, batch_size
                )

        for met in metric_funcs:
            metrics.update_by_type(met.avg_type(), met.name, **met(**batch))
        return batch

    def _log_batch(self, batch_idx, batch, mode="train"):
        index = torch.randint(len(batch["mix"]), ()).item()
        sample_id = f"{batch['id1'][index]}_{batch['id2'][index]}"
        audio_keys: Sequence[str] = self.cfg_trainer.get(
            "log_audio_keys",
            (
                "mix",
                "mix_original",
                "s1",
                "s1_original",
                "s2",
                "s2_original",
                "prediction1",
                "prediction2",
            ),
        )
        for key in audio_keys:
            if key not in batch:
                continue
            lengths = batch.get(f"{key}_length")
            if lengths is None and key.startswith("prediction"):
                lengths = batch["mix_length"]
            if lengths is None:
                raise KeyError(f"Missing lengths for {key}")
            name = f"{sample_id}/{key}"
            self.log_audio(
                batch[key],
                lengths,
                batch["sample_rate"],
                name=f"audio/{name}",
                index=index,
            )
        for key in ("mix", "mix_original", "s1", "s1_original", "s2", "s2_original"):
            spec_key = f"{key}_spectrogram"
            if spec_key not in batch:
                continue
            self.log_spectrogram(
                batch[spec_key],
                batch[f"{spec_key}_length"],
                name=f"spectrogram/{sample_id}/{key}",
                index=index,
            )
