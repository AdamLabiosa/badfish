"""Input/output transforms between the badfish data and the pi0.5 model.

Modelled on openpi's libero_policy.py.  Used both in training (on dataset
samples, after the repack in configs.py) and at inference, where the client
sends exactly these keys:

    observation/wrist_image   HxWx3 uint8 RGB.  Resize the 1280x720 camera frame to
                              320x180 with cv2.INTER_AREA first, as the converter did.
    observation/global_image  same, only for a model trained with the global camera
    observation/state         (9,) flange pose, preprocessing/pose_format.py
    prompt                    "gut the fish"

The policy returns {"actions": (action_horizon, 9)}: absolute flange poses
(pose_format.vec_to_pose() -> 4x4 for IK).
"""

from __future__ import annotations

import dataclasses

import einops
import numpy as np
from openpi import transforms
from openpi.models import model as _model

# x, y, z (mm) + 6D rotation; see preprocessing/pose_format.py.  No gripper/tool dimension.
ACTION_DIM = 9


def _parse_image(image) -> np.ndarray:
    # LeRobot hands images over as float32 CHW in [0, 1]; the inference client sends uint8 HWC.
    image = np.asarray(image)
    if np.issubdtype(image.dtype, np.floating):
        image = (255 * image).astype(np.uint8)
    if image.shape[0] == 3:
        image = einops.rearrange(image, "c h w -> h w c")
    return image


@dataclasses.dataclass(frozen=True)
class BadfishInputs(transforms.DataTransformFn):
    model_type: _model.ModelType

    def __call__(self, data: dict) -> dict:
        wrist = _parse_image(data["observation/wrist_image"])
        # pi0/pi0.5 mask out missing views; pi0-FAST expects every mask True.
        missing = np.True_ if self.model_type == _model.ModelType.PI0_FAST else np.False_

        # The wrist camera moves with the tool, so it goes in a wrist slot. The
        # third-person slot holds the fixed global camera when it is used, otherwise padding.
        if "observation/global_image" in data:
            base, base_mask = _parse_image(data["observation/global_image"]), np.True_
        else:
            base, base_mask = np.zeros_like(wrist), missing

        inputs = {
            "state": np.asarray(data["observation/state"], dtype=np.float32),
            "image": {
                "base_0_rgb": base,
                "left_wrist_0_rgb": wrist,
                "right_wrist_0_rgb": np.zeros_like(wrist),
            },
            "image_mask": {
                "base_0_rgb": base_mask,
                "left_wrist_0_rgb": np.True_,
                "right_wrist_0_rgb": missing,
            },
        }
        if "actions" in data:
            inputs["actions"] = np.asarray(data["actions"], dtype=np.float32)
        if "prompt" in data:
            inputs["prompt"] = data["prompt"]
        return inputs


@dataclasses.dataclass(frozen=True)
class BadfishOutputs(transforms.DataTransformFn):
    def __call__(self, data: dict) -> dict:
        # The model works in 32 padded dimensions; only the first 9 are ours.
        return {"actions": np.asarray(data["actions"][..., :ACTION_DIM])}
