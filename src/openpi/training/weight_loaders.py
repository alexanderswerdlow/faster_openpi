import dataclasses
import logging
import re
from typing import Protocol, runtime_checkable

import flax.traverse_util
import jax
import numpy as np

import openpi.models.model as _model
import openpi.shared.array_typing as at
import openpi.shared.download as download

logger = logging.getLogger(__name__)


@runtime_checkable
class WeightLoader(Protocol):
    def load(self, params: at.Params) -> at.Params:
        """Loads the model weights.

        Args:
            params: Parameters of the model. This is a nested structure of array-like objects that
                represent the model's parameters.

        Returns:
            Loaded parameters. The structure must be identical to `params`. If returning a subset of
            the parameters the loader must merge the loaded parameters with `params`.
        """


@dataclasses.dataclass(frozen=True)
class NoOpWeightLoader(WeightLoader):
    def load(self, params: at.Params) -> at.Params:
        return params


@dataclasses.dataclass(frozen=True)
class CheckpointWeightLoader(WeightLoader):
    """Loads an entire set of weights from a checkpoint.

    Compatible with:
      trained checkpoints:
        example: "./checkpoints/<config>/<exp>/<step>/params"
      released checkpoints:
        example: "gs://openpi-assets/checkpoints/<model>/params"
    """

    params_path: str

    def load(self, params: at.Params) -> at.Params:
        # We are loading np.ndarray and relying on the training code to properly convert and shard the params.
        loaded_params = _model.restore_params(download.maybe_download(self.params_path), restore_type=np.ndarray)
        loaded_params = _maybe_resize_positional_embeddings(loaded_params, params)
        # Add all missing LoRA weights.
        return _merge_params(loaded_params, params, missing_regex=".*lora.*")


@dataclasses.dataclass(frozen=True)
class PaliGemmaWeightLoader(WeightLoader):
    """Loads weights from the official PaliGemma checkpoint.

    This will overwrite existing weights with similar names while keeping all extra weights intact.
    This allows us to support the action expert which is used by the Pi0 model.
    """

    def load(self, params: at.Params) -> at.Params:
        path = download.maybe_download(
            "gs://vertex-model-garden-paligemma-us/paligemma/pt_224.npz", gs={"token": "anon"}
        )
        with path.open("rb") as f:
            flat_params = dict(np.load(f, allow_pickle=False))
        loaded_params = {"PaliGemma": flax.traverse_util.unflatten_dict(flat_params, sep="/")["params"]}
        # Add all missing weights.
        return _merge_params(loaded_params, params, missing_regex=".*")


def _merge_params(loaded_params: at.Params, params: at.Params, *, missing_regex: str) -> at.Params:
    """Merges the loaded parameters with the reference parameters.

    Args:
        loaded_params: The parameters to merge.
        params: The reference parameters.
        missing_regex: A regex pattern for all missing keys that should be merged from the reference parameters.

    Returns:
        A new dictionary with the merged parameters.
    """
    flat_ref = flax.traverse_util.flatten_dict(params, sep="/")
    flat_loaded = flax.traverse_util.flatten_dict(loaded_params, sep="/")

    # First, take all weights that are a subset of the reference weights.
    result = {}
    for k, v in flat_loaded.items():
        if k in flat_ref:
            result[k] = v.astype(flat_ref[k].dtype) if v.dtype != flat_ref[k].dtype else v

    flat_loaded.clear()

    # Then, merge any missing weights as defined by the missing regex.
    pattern = re.compile(missing_regex)
    for k in {k for k in flat_ref if pattern.fullmatch(k)}:
        if k not in result:
            result[k] = flat_ref[k]

    return flax.traverse_util.unflatten_dict(result, sep="/")


def _maybe_resize_positional_embeddings(loaded_params: at.Params, params: at.Params) -> at.Params:
    flat_loaded = flax.traverse_util.flatten_dict(loaded_params, sep="/")
    flat_ref = flax.traverse_util.flatten_dict(params, sep="/")

    key = "PaliGemma/img/pos_embedding"
    if key not in flat_loaded or key not in flat_ref:
        return loaded_params

    loaded_value = flat_loaded[key]
    ref_value = flat_ref[key]
    if loaded_value.shape == ref_value.shape:
        return loaded_params

    resized_value = _resize_siglip_pos_embedding(loaded_value, ref_value.shape)
    if resized_value is None:
        return loaded_params

    logger.info("Resized %s from %s to %s", key, loaded_value.shape, ref_value.shape)
    flat_loaded[key] = resized_value.astype(ref_value.dtype) if resized_value.dtype != ref_value.dtype else resized_value
    return flax.traverse_util.unflatten_dict(flat_loaded, sep="/")


def _resize_siglip_pos_embedding(pos_embedding: np.ndarray, target_shape: tuple[int, ...]) -> np.ndarray | None:
    if pos_embedding.ndim != 3 or len(target_shape) != 3:
        return None
    if pos_embedding.shape[0] != target_shape[0] or pos_embedding.shape[2] != target_shape[2]:
        return None

    src_tokens = pos_embedding.shape[1]
    dst_tokens = target_shape[1]
    if src_tokens == dst_tokens:
        return pos_embedding

    src_hw = int(np.sqrt(src_tokens))
    dst_hw = int(np.sqrt(dst_tokens))
    if src_hw * src_hw != src_tokens or dst_hw * dst_hw != dst_tokens:
        return None

    src_grid = np.asarray(pos_embedding, dtype=np.float32).reshape(pos_embedding.shape[0], src_hw, src_hw, pos_embedding.shape[2])
    resized_grid = jax.image.resize(src_grid, (target_shape[0], dst_hw, dst_hw, target_shape[2]), method="bicubic")
    return np.asarray(resized_grid, dtype=np.float32).reshape(target_shape)
