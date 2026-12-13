"""Apply project settings at NVlabs' configuration boundary."""

import math
import sys

from src.gan.baseline import upstream_path


def run_training_cli(config, configure_loss=None):
    """Run the original CLI with optional optimizer and loss overrides."""
    sys.path.insert(0, str(upstream_path(config)))
    import train

    original_setup = train.setup_training_loop_kwargs
    settings = config["training"]

    def setup(**kwargs):
        if "r1_gamma" in settings:
            gamma = float(settings["r1_gamma"])
            if not math.isfinite(gamma) or gamma < 0:
                raise ValueError("training.r1_gamma doit être fini et positif ou nul.")
            kwargs["gamma"] = gamma
        description, options = original_setup(**kwargs)
        for key, optimizer in (
            ("G_lr", options.G_opt_kwargs),
            ("D_lr", options.D_opt_kwargs),
        ):
            if key in settings:
                rate = float(settings[key])
                if not math.isfinite(rate) or rate <= 0:
                    raise ValueError(
                        f"training.{key} doit être fini et strictement positif."
                    )
                optimizer.lr = rate
        if configure_loss is not None:
            configure_loss(options.loss_kwargs)
            description = f"coherence-{description}"
        return description, options

    train.setup_training_loop_kwargs = setup
    try:
        train.main()
    finally:
        train.setup_training_loop_kwargs = original_setup
