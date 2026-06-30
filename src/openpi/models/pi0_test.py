import flax.nnx as nnx
import jax

import openpi.models.pi0_config as _pi0_config
import openpi.shared.array_typing as at


def _get_filtered_state(config: _pi0_config.Pi0Config, filter) -> nnx.State:
    with at.disable_typechecking():
        abstract_model = nnx.eval_shape(config.create, jax.random.key(0))
    return nnx.state(abstract_model, filter).flat_state()


def _get_frozen_state(config: _pi0_config.Pi0Config) -> nnx.State:
    return _get_filtered_state(config, nnx.All(nnx.Param, config.get_freeze_filter()))


def _get_trainable_state(config: _pi0_config.Pi0Config, freeze_filter) -> nnx.State:
    return _get_filtered_state(config, nnx.All(nnx.Param, nnx.Not(freeze_filter)))


def _path_strings(state: nnx.State) -> list[str]:
    return ["/".join(str(x) for x in path) for path in state]


def test_pi0_full_finetune():
    config = _pi0_config.Pi0Config()
    state = _get_frozen_state(config)
    assert len(state) == 0


def test_pi0_gemma_lora():
    config = _pi0_config.Pi0Config(paligemma_variant="gemma_2b_lora")
    state = _get_frozen_state(config)
    paths = _path_strings(state)
    assert len(state) == 9
    assert all("lora" not in p for p in paths)
    assert all("llm" in p for p in paths)
    assert all("_1" not in p for p in paths)


def test_pi0_action_expert_lora():
    config = _pi0_config.Pi0Config(action_expert_variant="gemma_300m_lora")
    state = _get_frozen_state(config)
    paths = _path_strings(state)
    # excluding embedder, rest of the params should be same as gemma_lora.
    assert len(state) == 8
    assert all("lora" not in p for p in paths)
    assert all("llm" in p for p in paths)
    # all frozen params should have _1 in their path since it's the action expert.
    assert all("_1" in p for p in paths)


def test_pi0_all_lora():
    config = _pi0_config.Pi0Config(paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m_lora")
    state = _get_frozen_state(config)
    paths = _path_strings(state)
    # sum of gemma_lora and action_expert_lora's frozen params.
    assert len(state) == 17
    assert all("lora" not in p for p in paths)
    assert all("llm" in p for p in paths)


def test_pi05_all_lora_only_trainable_params_are_adapters():
    config = _pi0_config.Pi0Config(
        pi05=True,
        paligemma_variant="gemma_2b_lora",
        action_expert_variant="gemma_300m_lora",
    )
    state = _get_trainable_state(config, config.get_lora_only_freeze_filter())
    paths = _path_strings(state)
    assert len(state) > 0
    assert all("lora" in p for p in paths)


def test_pi05_action_expert_only_lora_trainables_are_scoped_to_action_expert():
    config = _pi0_config.Pi0Config(
        pi05=True,
        paligemma_variant="gemma_2b_lora",
        action_expert_variant="gemma_300m_lora",
    )
    state = _get_trainable_state(config, config.get_lora_only_freeze_filter(action_expert_only=True))
    paths = _path_strings(state)
    assert len(state) > 0
    assert all("lora" in p for p in paths)
    assert all("_1" in p for p in paths)
