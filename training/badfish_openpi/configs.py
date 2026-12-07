"""openpi training configs for the badfish demos.

openpi keeps its configs in a module-level registry (openpi.training.config._CONFIGS_DICT);
register() adds ours to it, so openpi's own scripts and helpers (get_config, cli,
create_trained_policy) work with them unchanged.  train.py and compute_norm_stats.py
call register() first.

Settings follow openpi's pi05 fine-tuning examples (pi05_droid_finetune,
pi05_aloha_pen_uncap): full fine-tune from pi05_base, batch 32, openpi's default
optimizer / LR schedule / EMA, 20k steps.
"""

from __future__ import annotations

import dataclasses
import pathlib

import openpi.models.model as _model
import openpi.models.pi0_config as pi0_config
import openpi.training.config as _config
import openpi.training.weight_loaders as weight_loaders
import openpi.transforms as _transforms
from typing_extensions import override

from badfish_openpi import policy

# Written by preprocessing/convert_to_openpi.py; the job finds it at $HF_LEROBOT_HOME/<repo id>.
DATASET = "badfish/gut_fish_1201_wrist"
PI05_BASE = "gs://openpi-assets/checkpoints/pi05_base/params"  # served from $OPENPI_DATA_HOME on CHTC


@dataclasses.dataclass(frozen=True)
class BadfishDataConfig(_config.DataConfigFactory):
    # Cameras in the dataset, stored as <cam>_image ("wrist", optionally "global").
    cameras: tuple[str, ...] = ("wrist",)
    # Train on actions relative to the current state (openpi's usual choice for absolute
    # targets). All 9 dims: position and 6D rotation; there is no gripper dimension.
    delta_actions: bool = True

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> _config.DataConfig:
        # Dataset keys -> the keys the inference client sends (see policy.py).
        mapping = {f"observation/{cam}_image": f"{cam}_image" for cam in self.cameras}
        mapping.update({"observation/state": "state", "actions": "actions", "prompt": "prompt"})
        repack_transforms = _transforms.Group(inputs=[_transforms.RepackTransform(mapping)])

        data_transforms = _transforms.Group(
            inputs=[policy.BadfishInputs(model_type=model_config.model_type)],
            outputs=[policy.BadfishOutputs()],
        )
        if self.delta_actions:
            mask = _transforms.make_bool_mask(policy.ACTION_DIM)
            data_transforms = data_transforms.push(
                inputs=[_transforms.DeltaActions(mask)],
                outputs=[_transforms.AbsoluteActions(mask)],
            )

        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=repack_transforms,
            data_transforms=data_transforms,
            model_transforms=_config.ModelTransformFactory()(model_config),
        )


def _data(repo_id: str = DATASET, cameras: tuple[str, ...] = ("wrist",)) -> BadfishDataConfig:
    # prompt_from_task: the prompt is each frame's LeRobot task ("gut the fish").
    return BadfishDataConfig(
        repo_id=repo_id, cameras=cameras, base_config=_config.DataConfig(prompt_from_task=True)
    )


CONFIGS = [
    _config.TrainConfig(
        name="pi05_badfish",
        project_name="badfish",
        # 30 steps = 1 s at 30 fps. pi05 defaults: discrete state input, 32-dim padded actions.
        model=pi0_config.Pi0Config(pi05=True, action_horizon=30),
        data=_data(),
        weight_loader=weight_loaders.CheckpointWeightLoader(PI05_BASE),
        batch_size=32,
        num_train_steps=20_000,
        log_interval=50,
        # Only the final step is saved (openpi always saves num_train_steps - 1). A job that dies
        # early leaves no checkpoint; the run takes ~8-12 h of the 24 h limit.
        save_interval=1_000_000,
        keep_period=None,
        num_workers=6,
    ),
    # Same model and data, a few steps: checks the whole CHTC path (offline weights,
    # data, GPU memory, checkpoint staging) and measures the step time.
    _config.TrainConfig(
        name="pi05_badfish_smoke",
        project_name="badfish",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=30),
        data=_data(),
        weight_loader=weight_loaders.CheckpointWeightLoader(PI05_BASE),
        batch_size=32,
        num_train_steps=60,
        log_interval=10,
        save_interval=1_000,  # one checkpoint, at the last step
        keep_period=None,
        num_workers=6,
        wandb_enabled=False,
    ),
]


def register() -> None:
    for config in CONFIGS:
        _config._CONFIGS_DICT[config.name] = config  # noqa: SLF001
