import hydra
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from src.datasets.data_utils import get_dataloaders
from src.logger import CometMLWriter
from src.trainer.benchmark import Benchmark
from src.utils.init_utils import set_random_seed, setup_saving_and_logging_inference


@hydra.main(version_base=None, config_path="src/configs", config_name="benchmark")
def main(config: DictConfig) -> None:
    set_random_seed(config.trainer.seed)
    logger, save_dir = setup_saving_and_logging_inference(config)
    if config.trainer.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = config.trainer.device
    loaders, transforms = get_dataloaders(config, device)
    model = instantiate(config.model).to(device)

    benchmark = Benchmark(model, config, device, loaders, save_dir, logger, transforms)
    results = benchmark.run()

    if config.get("writer") is not None:
        writer: CometMLWriter = instantiate(
            config.writer, logger, OmegaConf.to_container(config, resolve=True)
        )
        try:
            writer.exp.log_parameters(
                {
                    name: results[name]
                    for name in ("gpu", "torch_version", "cuda_version", "warmup_steps")
                }
            )
            writer.set_step(0, mode="benchmark")
            writer.add_scalars(
                {
                    name: results[name]
                    for name in (
                        "parameters",
                        "trainable_parameters",
                        "model_size_bytes",
                    )
                }
            )
            for part, part_results in results["partitions"].items():
                writer.set_step(0, mode=f"benchmark_{part}")
                writer.add_scalars(
                    {name: value for name, value in part_results.items() if name != "records"}
                )
        finally:
            writer.exp.end()


if __name__ == "__main__":
    main()
