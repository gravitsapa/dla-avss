import hydra
import torch
from hydra.utils import instantiate

from src.datasets.data_utils import get_dataloaders
from src.trainer.benchmark import Benchmark
from src.utils.init_utils import set_random_seed, setup_saving_and_logging_inference


@hydra.main(version_base=None, config_path="src/configs", config_name="benchmark")
def main(config):
    set_random_seed(config.trainer.seed)
    logger, save_dir = setup_saving_and_logging_inference(config)
    if config.trainer.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = config.trainer.device
    loaders, transforms = get_dataloaders(config, device)
    model = instantiate(config.model).to(device)

    benchmark = Benchmark(model, config, device, loaders, save_dir, logger, transforms)
    benchmark.run()


if __name__ == "__main__":
    main()
