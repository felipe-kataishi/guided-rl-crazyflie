from typing import Any, Dict, List, Optional, Tuple, Type, Union

import numpy as np
import torch as th
from gymnasium import spaces
from torch import nn

from stable_baselines3.common.distributions import DiagGaussianDistribution, make_proba_distribution
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor, FlattenExtractor, MlpExtractor, NatureCNN, create_mlp
from stable_baselines3.common.type_aliases import Schedule
from stable_baselines3.common.type_aliases import PyTorchObs, Schedule

class PPOPolicy(ActorCriticPolicy):
    """
    Custom Actor-Critic policy for PPO that is centered around an expert's action.
    The actor learns a perturbation to apply to the expert's action.

    :param observation_space: Observation space.
    :param action_space: Action space.
    :param lr_schedule: Learning rate schedule.
    :param net_arch: The network architecture for the policy and value networks.
    :param activation_fn: The activation function.
    :param ortho_init: Whether to use orthogonal initialization for weights.
    :param use_sde: Whether to use State Dependent Exploration (SDE).
    :param log_std_init: Initial value for the log standard deviation.
    :param full_std: Whether the standard deviation is a vector or a scalar.
    :param use_expln: Use ``expln()`` for the standard deviation network.
    :param squash_output: For continuous actions, whether to squash the output using a Tanh function.
    :param features_extractor_class: The features extractor to use.
    :param features_extractor_kwargs: Keyword arguments for the features extractor.
    :param normalize_images: Whether to normalize images.
    :param optimizer_class: The optimizer to use.
    :param optimizer_kwargs: Additional keyword arguments for the optimizer.
    """

    def __init__(
        self,
        observation_space: spaces.Space,
        action_space: spaces.Space,
        lr_schedule: Schedule,
        net_arch: Optional[List[Union[int, Dict[str, List[int]]]]] = None,
        activation_fn: Type[nn.Module] = nn.Tanh,
        ortho_init: bool = True,
        use_sde: bool = False,
        log_std_init: float = 0.0,
        full_std: bool = True,
        use_expln: bool = False,
        squash_output: bool = False,
        features_extractor_class: Type[BaseFeaturesExtractor] = FlattenExtractor,
        features_extractor_kwargs: Optional[Dict[str, Any]] = None,
        normalize_images: bool = True,
        optimizer_class: Type[th.optim.Optimizer] = th.optim.Adam,
        optimizer_kwargs: Optional[Dict[str, Any]] = None,
        phi: float = 0.3, # Perturbation scale factor
    ):
        self.phi = phi
        self.local_expert = None # This will be set by the main algorithm class

        super().__init__(
            observation_space,
            action_space,
            lr_schedule,
            net_arch,
            activation_fn,
            ortho_init,
            use_sde,
            log_std_init,
            full_std,
            use_expln,
            squash_output,
            features_extractor_class,
            features_extractor_kwargs,
            normalize_images,
            optimizer_class=optimizer_class,
            optimizer_kwargs=optimizer_kwargs,
        )


    def _build_mlp_extractor(self) -> None:
        """
        Create the policy and value network.
        This method overrides the parent class to create an actor that
        accepts both observation and expert action features.
        """
        # Note: This implementation assumes MlpPolicy.
        # For CnnPolicy, this would need to handle image features differently.
        action_dim = self.action_space.shape[-1]
        
        # ACTOR
        # The actor's input size is the observation feature dimension + the expert action dimension
        actor_input_dim  = self.features_dim + action_dim
        net_arch = self.net_arch.copy()
        pi_arch, vf_arch = net_arch.pop("pi"), net_arch.pop("vf")
        
        self.actor_net = create_mlp(input_dim=actor_input_dim,output_dim=action_dim,net_arch= pi_arch,activation_fn=self.activation_fn, squash_output=False)
        #self.actor_mu = nn.Sequential(*self.actor_net)
        # VALUE FUNCTION
        # The critic (value function) only sees the observation
        self.value_net = create_mlp(input_dim=actor_input_dim, output_dim=-1, net_arch=vf_arch, activation_fn=self.activation_fn, squash_output=False)
        
        # This is not a shared network, so MlpExtractor is not used.
        # The self.mlp_extractor attribute is not set.
        #self.mlp_extractor = nn.Identity() # Placeholder

        self.mlp_extractor = MlpExtractor(
            actor_input_dim,
            net_arch=self.net_arch,
            activation_fn=self.activation_fn,
            device=self.device,
        )

        self.mlp_extractor_critic = MlpExtractor(
            actor_input_dim,
            net_arch=self.net_arch,
            activation_fn=self.activation_fn,
            device=self.device,
        )

        # Action distribution
        self.action_dist = DiagGaussianDistribution(action_dim)
        self.action_net = self.action_dist.proba_distribution_net(latent_dim=pi_arch[-1], log_std_init=self.log_std_init)

        

    def forward(
        self, obs: th.Tensor, deterministic: bool = False
    ) -> Tuple[th.Tensor, th.Tensor, th.Tensor]:
        """
        Forward pass in all networks (actor and critic).

        :param obs: Observation
        :param deterministic: Whether to sample or use the mode of the distribution
        :return: action, value, and log probability of the action
        """
        if self.local_expert is None:
            raise ValueError("Expert controller `local_expert` is not set in the policy.")

        # --- Common part ---
        obs_features = self.extract_features(obs)
          
        # --- Expert Action ---
        # Note: Expert action needs to be scaled from env space to [-1, 1]
        with th.no_grad():
            expert_action_raw = self.local_expert.get_action(obs)
            expert_action_scaled = self.scale_action(expert_action_raw.cpu().numpy())
            expert_action = th.as_tensor(expert_action_scaled, device=self.device, dtype=th.float32)

        # --- Actor (Policy) ---
        # Concatenate observation features and expert action for the actor
        actor_input = th.cat([obs_features, expert_action], dim=1)
        #latent_pi = self.actor_net(actor_input)
        #latent_pi = self.actor_mu(actor_input)
        latent_pi = self.mlp_extractor.forward_actor(actor_input)
        # Get the distribution for the perturbation
        distribution = self._get_action_dist_from_latent(latent_pi)
        
        # Sample the perturbation
        perturbation = distribution.get_actions(deterministic=deterministic)
        ##
        #   perturbation = th.clamp(perturbation, -1.0, 1.0).reshape(*self.action_space.shape)
        
        log_prob = distribution.log_prob(perturbation)

        # Final action is expert + scaled perturbation
        final_action = expert_action + self.phi * perturbation
        final_action = th.clamp(final_action, -1.0, 1.0).reshape((-1, *self.action_space.shape))

        # --- Critic (Value Function) ---

        #latent_vf = self.value_net(obs_features)
        latent_vf = self.mlp_extractor_critic.forward_critic(actor_input)
        value = self.value_net(latent_vf)
        
        return final_action, value, log_prob

    def evaluate_actions(self, obs: th.Tensor, actions: th.Tensor) -> Tuple[th.Tensor, th.Tensor, th.Tensor]:
        """
        Evaluate actions according to the current policy,
        given the observations.

        :param obs: Observation
        :param actions: The final actions that were taken (expert + perturbation)
        :return: value, log probability of the perturbation, and entropy of the distribution
        """
        if self.local_expert is None:
            raise ValueError("Expert controller `local_expert` is not set in the policy.")
            
        # --- Re-calculate perturbation from stored action ---
        with th.no_grad():
            expert_action_raw = self.local_expert.get_action(obs)
            expert_action_scaled = self.scale_action(expert_action_raw.cpu().numpy())
            expert_action = th.as_tensor(expert_action_scaled, device=self.device, dtype=th.float32)
        
        # The stored action is `final_action = expert_action + self.phi * perturbation`
        # So, `perturbation = (final_action - expert_action) / self.phi`
        perturbation = (actions - expert_action) / self.phi
        
        # --- Actor and Critic Forward Pass ---
        obs_features = self.extract_features(obs)
        # Actor
        actor_input = th.cat([obs_features, expert_action], dim=1)
        latent_pi = self.mlp_extractor.forward_actor(actor_input)
        distribution = self._get_action_dist_from_latent(latent_pi)
        log_prob = distribution.log_prob(perturbation)
        
        # Critic
        latent_vf = self.mlp_extractor_critic.forward_critic(actor_input)
        values = self.value_net(latent_vf)

        return values, log_prob, distribution.entropy()
        
    def _predict(self, observation: th.Tensor, deterministic: bool = False) -> th.Tensor:
        """
        Get the action from the policy.

        :param observation: the input observation
        :param deterministic: Whether to use stochastic or deterministic actions
        :return: the model's action
        """
        action, _, _ = self.forward(observation, deterministic)
        return action
    
    def predict_values(self, obs: PyTorchObs) -> th.Tensor:
        """
        Get the estimated values according to the current policy given the observations.

        :param obs: Observation
        :return: the estimated values.
        """

        obs_features = super().extract_features(obs, self.vf_features_extractor)

        with th.no_grad():
            expert_action_raw = self.local_expert.get_action(obs)
            expert_action_scaled = self.scale_action(expert_action_raw.cpu().numpy())
            expert_action = th.as_tensor(expert_action_scaled, device=self.device, dtype=th.float32)

        actor_input = th.cat([obs_features, expert_action], dim=1)

        latent_vf = self.mlp_extractor_critic.forward_critic(actor_input)
        return self.value_net(latent_vf)