import numpy as np

from openpi.training.weight_loaders import _maybe_resize_positional_embeddings


def test_maybe_resize_positional_embeddings_resizes_siglip_grid():
    loaded_params = {
        "PaliGemma": {
            "img": {
                "pos_embedding": np.arange(1 * 16 * 16 * 4, dtype=np.float32).reshape(1, 16 * 16, 4),
            }
        }
    }
    ref_params = {
        "PaliGemma": {
            "img": {
                "pos_embedding": np.zeros((1, 9 * 9, 4), dtype=np.float32),
            }
        }
    }

    resized_params = _maybe_resize_positional_embeddings(loaded_params, ref_params)
    resized = resized_params["PaliGemma"]["img"]["pos_embedding"]

    assert resized.shape == (1, 81, 4), resized.shape
    assert np.isfinite(resized).all()
