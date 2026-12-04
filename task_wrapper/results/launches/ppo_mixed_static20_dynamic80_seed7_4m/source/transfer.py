"""Transfer policy inputs while retaining the meaning of stages when PASS is inserted."""
import numpy as np


def transfer_sequence_weights(source, target):
    offsets = []
    for policy in (source.policy, target.policy):
        mapping, start = {}, 0
        for key, extractor in policy.features_extractor.extractors.items():
            size = getattr(extractor, 'output_dim', int(np.prod(policy.observation_space[key].shape)))
            mapping[key] = (start, size)
            start += size
        offsets.append(mapping)
    old, new = offsets
    pairs = []
    for key, (old_start, old_size) in old.items():
        if key not in new:
            raise ValueError(f"Refusing to drop learned input {key}.")
        new_start, new_size = new[key]
        if key == "task_progress" and old_size == 4 and new_size == 5:
            pairs.extend((old_start + a, new_start + b) for a, b in ((0, 0), (1, 1), (2, 2), (2, 3), (3, 4)))
        elif key in ('task_progress', 'slot') and new_size == old_size + 1:
            pairs.extend((old_start + i, new_start + i) for i in range(old_size))
        elif old_size == new_size:
            pairs.extend((old_start + i, new_start + i) for i in range(old_size))
        else:
            raise ValueError(f"Unsupported observation change {key}: {old_size} -> {new_size}.")
    source_state, target_state = source.policy.state_dict(), target.policy.state_dict()
    for name, tensor in target_state.items():
        if name in ("mlp_extractor.policy_net.0.weight", "mlp_extractor.value_net.0.weight"):
            tensor.zero_()
            for a, b in pairs:
                tensor[:, b].copy_(source_state[name][:, a])
        elif name not in source_state and name.startswith(('features_extractor.', 'pi_features_extractor.', 'vf_features_extractor.')):
            continue  # Keep newly learned embedding tables randomly initialized.
        elif name in source_state and tensor.shape == source_state[name].shape:
            tensor.copy_(source_state[name])
        elif (name.endswith('.active_task_token.embedding.weight') and name in source_state
              and tensor.ndim == 2 and tensor.shape[0] == source_state[name].shape[0] + 1
              and tensor.shape[1] == source_state[name].shape[1]):
            tensor[:source_state[name].shape[0]].copy_(source_state[name])
        else:
            raise ValueError(f"Incompatible parameter {name}.")
    target.policy.load_state_dict(target_state)
    expanded_stages = old.get('task_progress', (0, 0))[1] == 4 and new.get('task_progress', (0, 0))[1] == 5
    return {"kind": "semantic_observation_transfer", "old_features": source.policy.features_extractor.features_dim,
            "new_features": target.policy.features_extractor.features_dim, "optimizer_reset": True,
            "pretrained_weights_loaded": True,
            "stage_mapping": ("BACK->BACK; SIDE->SIDE; old FRONT->PASS and FRONT; DONE->DONE" if expanded_stages
                              else 'Existing context columns copied unchanged'),
            "new_input_connections": "Existing columns copied by key; added feature columns initialized to zero"}


def source_observation(observation, source_space):
    obs = {key: observation[key] for key in source_space.spaces}
    if "task_progress" in obs and obs["task_progress"].shape != source_space["task_progress"].shape:
        stage = int(obs["task_progress"].argmax())
        if source_space['task_progress'].shape == (4,) and obs['task_progress'].shape == (5,):
            obs["task_progress"] = np.eye(4, dtype=np.float32)[(0, 1, 2, 2, 3)[stage]]
        elif source_space['task_progress'].shape == (5,) and obs['task_progress'].shape == (6,):
            obs['task_progress'] = obs['task_progress'][:5]
        else:
            raise ValueError('Unsupported task_progress compatibility mapping.')
    if 'slot' in obs and obs['slot'].shape != source_space['slot'].shape:
        if source_space['slot'].shape != (4,) or obs['slot'].shape != (5,):
            raise ValueError('Unsupported slot compatibility mapping.')
        obs['slot'] = obs['slot'][:4]
    return obs
