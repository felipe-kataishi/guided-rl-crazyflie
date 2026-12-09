# Trained policies

One directory per variant, named by the tag used throughout the repository.
Each holds the `best_model.zip` produced by stable-baselines3 and a
`SOURCE.txt` naming the original training run, so a checkpoint can always be
traced back to the experiment that produced it.

`export_policies.py` reads only `policy.pth` from inside each archive, using
`zipfile` and `torch`. Neither stable-baselines3, gymnasium nor a GPU is
required.

The actor is `Linear → Tanh → Linear → Tanh → Linear → Tanh`; the final tanh
comes from `squash_output=True` and is what bounds the correction to [−1, 1]
before φ scales it. The PAG actors take 28 inputs (24 observation + 4 guide
action); the TD3 actor takes 24.

| tag | architecture | parameters |
|---|---|---|
| `td3_64_64` | [64,64] | 6 020 |
| `pag_64_64` | [64,64] | 6 276 |
| `pag_32_32` | [32,32] | 2 116 |
| `pag_32_15` | [32,15] | 1 487 |
| `pag_16_16` | [16,16] | 804 |
| `pag_16_8` | [16,8] | 636 |

> The TD3 baseline uses a 24-dimensional observation that matches the PAG
> layout. Earlier TD3 runs in the same training campaign used a 21-dimensional
> observation (summed integral error in place of the target position and
> velocity) and are **not** comparable; `export_policies.py` rejects a
> checkpoint whose input dimension does not match its variant.
