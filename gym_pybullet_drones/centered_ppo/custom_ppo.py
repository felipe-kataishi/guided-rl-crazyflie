from typing import Any, Dict, Optional, Tuple, Type, TypeVar, Union

import numpy as np
import torch as th
from gymnasium import spaces

from stable_baselines3.common.on_policy_algorithm import OnPolicyAlgorithm
from stable_baselines3.common.policies import BasePolicy
from stable_baselines3.common.type_aliases import GymEnv, MaybeCallback, Schedule
from stable_baselines3.ppo.ppo import PPO

# Import the custom policy
from .policies import PPOPolicy

# Import expert controllers
from gym_pybullet_drones.envs.expert.PIDController import PIDControl
from gym_pybullet_drones.RL.toy_example.Expert_PIController import ExpertPIController

SelfCustomPPO = TypeVar("SelfCustomPPO", bound="CustomPPO") 

class CustomPPO(PPO):
    """
    Custom Proximal Policy Optimization (PPO) algorithm that centers its actions
    around an expert policy.

    :param policy: The policy model to use (MlpPolicy, CnnPolicy, ...).
    :param env: The environment to learn from.
    :param learning_rate: The learning rate for the Adam optimizer.
    :param n_steps: The number of steps to run for each environment per update.
    :param batch_size: The number of samples in a minibatch.
    :param n_epochs: The number of epochs to train on the rollout buffer.
    :param gamma: The discount factor.
    :param gae_lambda: Factor for trade-off of bias vs variance for GAE.
    :param clip_range: Clipping parameter for PPO.
    :param ent_coef: Entropy coefficient for the loss calculation.
    :param vf_coef: Value function coefficient for the loss calculation.
    :param max_grad_norm: The maximum value for the gradient clipping.
    :param use_sde: Whether to use generalized State Dependent Exploration (gSDE).
    :param sde_sample_freq: Sample a new noise matrix every n steps when using gSDE.
    :param policy_kwargs: Additional arguments to be passed to the policy on creation.
    :param tensorboard_log: The log location for Tensorboard.
    :param verbose: The verbosity level.
    :param seed: Seed for the pseudo-random generators.
    :param device: Device (cpu, cuda, ...).
    :param _init_setup_model: Whether or not to build the network at the creation of the instance.
    """
    policy_aliases: Dict[str, Type[BasePolicy]] = {
        "MlpPolicy": PPOPolicy,
        # Add CnnPolicy and MultiInputPolicy if they are adapted as well
        # "CnnPolicy": CustomCnnPolicy,
        # "MultiInputPolicy": CustomMultiInputPolicy,
    }

    def __init__(
        self,
        policy: Union[str, Type[PPOPolicy]],
        env: Union[GymEnv, str],
        learning_rate: Union[float, Schedule] = 3e-4,
        n_steps: int = 2048,
        batch_size: int = 64,
        n_epochs: int = 10,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_range: Union[float, Schedule] = 0.2,
        clip_range_vf: Union[None, float, Schedule] = None,
        normalize_advantage: bool = True,
        ent_coef: float = 0.0,
        vf_coef: float = 0.5,
        max_grad_norm: float = 0.5,
        use_sde: bool = False,
        sde_sample_freq: int = -1,
        target_kl: Optional[float] = None,
        tensorboard_log: Optional[str] = None,
        policy_kwargs: Optional[Dict[str, Any]] = None,
        verbose: int = 0,
        seed: Optional[int] = None,
        device: Union[th.device, str] = "auto",
        _init_setup_model: bool = True,
    ):
        super().__init__(
            policy=policy,
            env=env,
            learning_rate=learning_rate,
            n_steps=n_steps,
            batch_size=batch_size,
            n_epochs=n_epochs,
            gamma=gamma,
            gae_lambda=gae_lambda,
            clip_range=clip_range,
            clip_range_vf=clip_range_vf,
            normalize_advantage=normalize_advantage,
            ent_coef=ent_coef,
            vf_coef=vf_coef,
            max_grad_norm=max_grad_norm,
            use_sde=use_sde,
            sde_sample_freq=sde_sample_freq,
            target_kl=target_kl,
            tensorboard_log=tensorboard_log,
            policy_kwargs=policy_kwargs,
            verbose=verbose,
            seed=seed,
            device=device,
            _init_setup_model=False, # Wait to setup model until expert is ready
        )

        if _init_setup_model:
            self._setup_model()
        # Initialize the expert controller
        # This logic is copied from the CustomTD3 implementation
        try:
            # Assumes a vectorized environment
            self.policy.local_expert = PIDControl(self.env.envs[0].env)
        except AttributeError:
            try:
                self.policy.local_expert = ExpertPIController(self.env.envs[0].env)
            except AttributeError:
                # Fallback for non-vectorized or differently structured envs
                try:
                    self.policy.local_expert = PIDControl(self.env.env)
                except AttributeError:
                    pass