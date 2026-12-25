"""Model-bound policy for C's contour assembly."""
import json
import logging
from pathlib import Path
from types import SimpleNamespace

from pydantic import BaseModel, ConfigDict, Field, model_validator


class CCalibration(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    model_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    candidate_threshold: float
    weak: float
    strong: float
    seed: float
    retry_quality: float
    witness_floor: float
    witness_radius: float = Field(gt=0, le=15)
    appearance_origin: float

    @model_validator(mode="after")
    def ordered(self):
        if not self.weak <= self.seed <= self.strong or self.retry_quality < self.weak:
            raise ValueError("Invalid C quality thresholds")
        return self


def calibration_path(model):
    return Path(model).with_suffix(".c-calibration.json")


def load_calibration(model):
    from backend.reconstruction import model_digest

    path = calibration_path(model)
    if not path.is_file():
        return None
    try:
        config = CCalibration.model_validate_json(path.read_bytes())
        if config.model_sha256 != model_digest(model):
            raise ValueError("C calibration does not match checkpoint")
        return config
    except (OSError, ValueError) as error:
        logging.getLogger(__name__).warning("Ignoring C calibration %s: %s", path, error)
        return None


def calibrated_options(opts, config):
    policy = {**opts.policy, "weak": config.weak, "strong": config.strong, "seed": config.seed}
    if "texture" in policy:
        policy["texture"] = {
            **policy["texture"],
            "witness_floor": config.witness_floor,
            "radius": config.witness_radius,
            "appearance_origin": config.appearance_origin,
        }
    retry = {**opts.retry, "quality": config.retry_quality} if opts.retry else None
    return SimpleNamespace(**{**vars(opts), "policy": policy, "retry": retry})
