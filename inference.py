import json
import logging
import warnings

import hydra
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from src.datasets.data_utils import get_dataloaders
from src.logger import CometMLWriter
from src.trainer import Inferencer
from src.utils.init_utils import set_random_seed, setup_saving_and_logging_inference
from src.utils.io_utils import ROOT_PATH

warnings.filterwarnings("ignore", category=UserWarning)


@hydra.main(version_base=None, config_path="src/configs", config_name="inference")
def main(config):
    """
    Main script for inference. Instantiates the model, metrics, and
    dataloaders. Runs Inferencer to calculate metrics and (or)
    save predictions.

    Args:
        config (DictConfig): hydra experiment config.
    """
    set_random_seed(config.trainer.seed)

    logger, save_dir = setup_saving_and_logging_inference(config)

    if config.trainer.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = config.trainer.device

    # setup data_loader instances
    # batch_transforms should be put on device
    dataloaders, batch_transforms = get_dataloaders(config, device)

    # build model architecture, then print to console
    model = instantiate(config.model).to(device)
    logger.info(model)

    # get metrics
    metrics = {"inference": []}
    for metric_type in ["inference"]:
        for metric_config in config.metrics.get(metric_type, []):
            # use text_encoder in metrics
            metric = instantiate(metric_config)
            metrics[metric_type].append(metric)

    # save_path for model predictions
    if config.trainer.save_predictions:
        save_path = save_dir / "predictions"
        save_path.mkdir(exist_ok=True, parents=True)
    else:
        save_path = None

    inferencer = Inferencer(
        model=model,
        config=config,
        device=device,
        dataloaders=dataloaders,
        batch_transforms=batch_transforms,
        save_path=save_path,
        logger=logger,
        metrics=metrics,
        skip_model_load=False,
    )

    logs = inferencer.run_inference()
    with (save_dir / "metrics.json").open("w", encoding="utf-8") as file:
        json.dump(logs, file, ensure_ascii=False, indent=2)

    if config.get("writer") is not None:
        writer: CometMLWriter = instantiate(
            config.writer, logger, OmegaConf.to_container(config, resolve=True)
        )
        try:
            for part, part_logs in logs.items():
                writer.set_step(0, mode=part)
                writer.add_scalars(part_logs)
        finally:
            writer.exp.end()


if __name__ == "__main__":
    main()
