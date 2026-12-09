"""Test script for RL agent problems and guides (single and multi-agent) using Gymnasium interface.

Agents are based on `stable_baselines3`'s implementation of A2C, PPO SAC, TD3, DDPG, RL with guides.

At the end, this script runs the best model found by one of the executions of `main_learn.py`


Classes Aviary are used as learning envs for the PPO algorithm.

Example
-------
In a terminal, run as:

    $ python main_learn.py  --environment 'hover' --algo 'ppo' --cpu 1 --training_steps 6e3 --multiagent false
    $ python main_learn.py --multiagent true

"""

import os
import time
from datetime import datetime
import argparse
import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import A2C
from stable_baselines3 import PPO
from stable_baselines3 import SAC
from stable_baselines3 import TD3
from stable_baselines3 import DDPG
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3.common.callbacks import EvalCallback, StopTrainingOnRewardThreshold
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.common.monitor import Monitor


from gym_pybullet_drones.utils.Logger import Logger
from gym_pybullet_drones.utils.utils import sync
from gym_pybullet_drones.envs.HoverAviary import HoverAviary
from gym_pybullet_drones.envs.WaypointTrackingAviary import WaypointTrackingAviary
from gym_pybullet_drones.envs.MultiHoverAviary import MultiHoverAviary
from gym_pybullet_drones.utils.utils import sync, str2bool
from gym_pybullet_drones.utils.enums import ObservationType, ActionType
from gym_pybullet_drones.centered_td3 import CustomTD3, TD3Policy, MultiInputPolicy
from gym_pybullet_drones.centered_ppo import CustomPPO, PPOPolicy
from gym_pybullet_drones.centered_sac import CustomSAC, SACPolicy

# Use the GPU for training
if not torch.cuda.is_available():
   raise NotImplementedError("No GPU")
else:
   device = torch.device('cuda')

DEFAULT_GUI = True
DEFAULT_RECORD_VIDEO = False
DEFAULT_PLOT = False
DEFAULT_OUTPUT_FOLDER = '/home/felipe/gym-pybullet-drones_I3S/gym_pybullet_drones/RL/results'
DEFAULT_COLAB = False

DEFAULT_ENV = 'waypointtracking' # ['takeoff', 'hover', 'flythrugate', 'tune', 'referencetracking','waypointtracking']
DEFAULT_ALGO = 'td3_guide' #on-policy: 'a2c','ppo', 'ppo_guide'; off-policy:'sac','td3', 'sac_guide', 'td3_guide';
DEFAULT_CPU = 1
DEFAULT_STEPS = 1e5
DEFAULT_OBS = ObservationType('kin_v2') # 'kin' or 'kin_v2' or 'kin_simple' or 'rgb'
DEFAULT_ACT = ActionType('srt') # 'srt' or 'rpm' or 'dyn' or 'ctbr' or  'pid' or 'vel' or 'one_d_rpm' or 'one_d_pid'
DEFAULT_PHI = 0.3 # PAG bound: [-phi, phi]

DEFAULT_MA = False
DEFAULT_AGENTS = 2

def run(environment=DEFAULT_ENV,
        algo=DEFAULT_ALGO,
        phi = DEFAULT_PHI,
        obs=DEFAULT_OBS,
        act=DEFAULT_ACT,
        cpu=DEFAULT_CPU,
        training_steps=DEFAULT_STEPS,
        multiagent=DEFAULT_MA,
        output_folder=DEFAULT_OUTPUT_FOLDER,
        gui=DEFAULT_GUI,
        plot=DEFAULT_PLOT,
        colab=DEFAULT_COLAB,
        record_video=DEFAULT_RECORD_VIDEO
        ):
    #### Save directory ########################################
    if (algo=="td3_guide" or algo=="ppo_guide" or algo=="sac_guide"):
        #filename = environment.upper()+"_Env"+"_"+algo.upper()+'/'+"OBS_" + obs.name + "_" + "ACT_" + act.name + "/"+ "PHI_"+ str(phi).replace(".","_")+ "/"+datetime.now().strftime("%m.%d.%Y_%H.%M.%S")+'/'
        filename = environment.upper()+"_Env"+"_"+algo.upper()+'_LQR'+'/'+"OBS_" + obs.name + "_" + "ACT_" + act.name + "/"+ "PHI_"+ str(phi).replace(".","_")+ "/"+datetime.now().strftime("%m.%d.%Y_%H.%M.%S")+'/'
    else:
        filename = environment.upper()+"_Env"+"_"+algo.upper()+'/'+"OBS_" + obs.name + "_" + "ACT_" + act.name + "/"+datetime.now().strftime("%m.%d.%Y_%H.%M.%S")+'/'
    callback_path = '/home/felipe/gym-pybullet-drones_I3S/gym_pybullet_drones/RL/callback/'+filename
    tensorboard_log_path = callback_path+'tb/'

    if not os.path.exists(callback_path):
        os.makedirs(callback_path)

    #### Create training and evaluation environments ###########

    if not multiagent:
        if environment == 'hover':
            train_env = make_vec_env(HoverAviary,
                                     env_kwargs=dict(obs=obs, act=act),
                                     n_envs=cpu,
                                     vec_env_cls=SubprocVecEnv,
                                     )
            eval_env = HoverAviary(obs=obs, act=act)

        elif environment == 'waypointtracking':
            train_env = make_vec_env(WaypointTrackingAviary,
                                     env_kwargs=dict(obs=obs, act=act),
                                     n_envs=cpu,
                                     # vec_env_cls=SubprocVecEnv
                                     )
            # eval_env = WaypointTrackingAviary(obs=obs, act=act, training=False)
            eval_env =make_vec_env(WaypointTrackingAviary,
                                     env_kwargs=dict(obs=obs, act=act,training=False),
                                     n_envs=cpu,
                                     # vec_env_cls=SubprocVecEnv
                                     )
    else:
        if environment == 'hover':
            train_env = make_vec_env(MultiHoverAviary,
                                     env_kwargs=dict(num_drones=DEFAULT_AGENTS, obs=obs, act=act),
                                     n_envs=cpu,
                                     )
            eval_env = MultiHoverAviary(num_drones=DEFAULT_AGENTS, obs=obs, act=act)

    #### Check the environment's spaces ########################
    print('[INFO] Action space:', train_env.action_space)
    print('[INFO] Observation space:', train_env.observation_space)

    
    #### Select the algorithm from Stable Baselines 3 ##########

    #### On-policy algorithms ##################################

    onpolicy_kwargs = dict(activation_fn=torch.nn.Tanh, #activation_fn=torch.nn.LeakyReLU,
                           net_arch=dict(vf=[64,64],pi=[64,64])#net_arch=[dict(vf=[64, 64], pi=[64, 64])]
                           ) #vf: critic;  pi: actor 
    # onpolicy_kwargs = dict(activation_fn=torch.nn.Tanh, #activation_fn=torch.nn.LeakyReLU,
    #                        net_arch=dict(vf=[256,256,256],pi=[256,256,256])#net_arch=[dict(vf=[64, 64], pi=[64, 64])]
    #                        ) #vf: critic;  pi: actor
    onpolicy_kwargs_guide = dict(activation_fn=torch.nn.Tanh, #activation_fn=torch.nn.LeakyReLU,
                                 net_arch=dict(vf=[64,64],pi=[16,16]),
                                 phi=phi,
                                )
    if algo == 'a2c':
        model = A2C('MlpPolicy',
                    train_env,
                    policy_kwargs=onpolicy_kwargs,
                    gamma=0.97,
                    tensorboard_log=tensorboard_log_path,
                    verbose=1)

    if algo == 'ppo':
        # model = PPO('MlpPolicy',
        #             train_env,
        #             policy_kwargs=onpolicy_kwargs,
        #             gamma = 0.97,
        #             tensorboard_log=tensorboard_log_path,
        #             verbose=1)
        model = PPO('MlpPolicy',
                    train_env,
                    policy_kwargs=onpolicy_kwargs,
                    gamma = 0.97,
                    #ent_coef=1e-2,
                    #n_steps=4096,
                    #batch_size=4096,
                    clip_range=0.2,
                    clip_range_vf=0.3,
                    # ent_reg=0.01,
                    tensorboard_log=tensorboard_log_path,
                    device=device,
                    verbose=1)

    if algo == 'ppo_guide':

        model = CustomPPO(policy=PPOPolicy, 
                          env=train_env,
                          gamma=0.97,
                          clip_range=0.2,
                          clip_range_vf=0.3,
                          policy_kwargs=onpolicy_kwargs_guide,
                          tensorboard_log=tensorboard_log_path,
                          device=device,
                          verbose=1)

    #### Off-policy algorithms #################################

    offpolicy_kwargs = dict(activation_fn=torch.nn.Tanh,
                           net_arch=dict(qf=[64, 64], pi=[64, 64]),#net_arch=[dict(qf=[64, 64], pi=[64, 64])]
                           ) #qf: critic;  pi: _getDroneStateVector 

    # offpolicy_kwargs = dict(activation_fn=torch.nn.Tanh,
    #                         net_arch=dict(qf=[256,256,256], pi=[256,256,256]),#net_arch=[dict(qf=[64, 64], pi=[64, 64])]
    #                        ) #qf: critic;  pi: _getDroneStateVector 

    offpolicy_kwargs_guide = dict(activation_fn=torch.nn.Tanh,
                           net_arch=dict(qf=[64, 64], pi=[16, 16]),
                           phi=phi,#net_arch=[dict(qf=[64, 64], pi=[64, 64])]
                           ) #qf: critic;  pi: actor 

    if algo == 'sac':
        n_actions = train_env.action_space.shape[-1]
        action_noise = NormalActionNoise(mean=np.zeros(n_actions), sigma=0.1 * np.ones(n_actions))

        model = SAC('MlpPolicy',
                    train_env,
                    policy_kwargs=offpolicy_kwargs,
                    action_noise=action_noise,
                    gamma=0.97,
                    buffer_size=int(1e6),
                    train_freq = (1,"step"),
                    tensorboard_log=tensorboard_log_path,
                    verbose=1)

    if algo == 'td3':

        n_actions = train_env.action_space.shape[-1]
        action_noise = NormalActionNoise(mean=np.zeros(n_actions), sigma=0.1 * np.ones(n_actions))

        model = TD3('MlpPolicy',
                    train_env,
                    policy_kwargs=offpolicy_kwargs,
                    gamma=0.97,
                    action_noise=action_noise,
                    batch_size=4096,
                    #learning_rate=0.0001,
                    buffer_size=int(1e6),
                    train_freq=(5, "step"),
                    device=device,
                    # train_freq=(10, "episode"),
                    tensorboard_log=tensorboard_log_path,
                    verbose=1)

    if algo == 'td3_guide':

        her_kwargs = dict(n_sampled_goal=4, 
                    goal_selection_strategy='future', 
                    online_sampling=True, 
                    max_episode_length=100)

        n_actions = train_env.action_space.shape[-1]
        action_noise = NormalActionNoise(mean=np.zeros(n_actions), sigma=0.1 * np.ones(n_actions))

        model = CustomTD3(policy=TD3Policy, 
                          env=train_env,
                          verbose=1,
                          gamma=0.97,
                          learning_rate=1E-3,
                          action_noise=action_noise,
                          policy_kwargs=offpolicy_kwargs_guide,
                          buffer_size=int(1e6),
                          #learning_rate=1e-3,
                          #train_freq=(10, "episode"),
                          train_freq = (1,"step"),
                          #seed=10,
                          tensorboard_log=tensorboard_log_path)

    if algo == 'sac_guide':

        her_kwargs = dict(n_sampled_goal=4, 
                    goal_selection_strategy='future', 
                    online_sampling=True, 
                    max_episode_length=100)

        n_actions = train_env.action_space.shape[-1]
        action_noise = NormalActionNoise(mean=np.zeros(n_actions), sigma=0.1 * np.ones(n_actions))

        model = CustomSAC(policy=SACPolicy, 
                          env=train_env,
                          verbose=1,
                          gamma=0.97,
                          learning_rate=1E-3,
                          action_noise=action_noise,
                          policy_kwargs=offpolicy_kwargs_guide,
                          buffer_size=int(1e6),
                          #learning_rate=1e-3,
                          #train_freq=(10, "episode"),
                          train_freq = (1,"step"),
                          #seed=10,
                          tensorboard_log=tensorboard_log_path)

    #### Target cumulative rewards (problem-dependent) ##########


    if DEFAULT_ACT == ActionType.ONE_D_RPM:
        target_reward = 474.15 if not multiagent else 949.5
    else:
        target_reward = 7000 if not multiagent else 920.

    #### Defining the Callback ##################################

    callback_on_best = StopTrainingOnRewardThreshold(reward_threshold=target_reward,
                                                     verbose=1)
    eval_callback = EvalCallback(eval_env,
                                 callback_on_new_best=callback_on_best,
                                 verbose=1,
                                 best_model_save_path=callback_path+'/',
                                 log_path=callback_path+'/',
                                 eval_freq=int(1000*cpu),
                                 deterministic=True,
                                 render=False)

    #### Train the model #######################################

    model.learn(total_timesteps=training_steps,
                callback=eval_callback,
                log_interval=2000,
                progress_bar=True,
                )
    #### Save the model ########################################
    model.save(callback_path+'final_model.zip')
    print(callback_path)

    #### Print training progression ############################
    with np.load(callback_path+'evaluations.npz') as data:
        for j in range(data['timesteps'].shape[0]):
            print(str(data['timesteps'][j])+","+str(data['results'][j][0]))

    ############################################################
    ############################################################
    ############################################################
    ############################################################
    ############################################################

    #### Evaluate the model ####################################
    if os.path.isfile(callback_path+'/best_model.zip'):
        path = callback_path+'/best_model.zip'
    else:
        print("[ERROR]: no model under the specified path", callback_path)
    if algo == 'ppo':
        model = PPO.load(path)
    elif algo =='td3':
        model = TD3.load(path)
    elif algo =='td3_guide':
        model = CustomTD3.load(path)
    elif algo =='sac_guide':
        model = CustomSAC.load(path)


    #### Show (and record a video of) the model's performance ##
    output_folder = output_folder + "/" + filename
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    if not multiagent:
        if environment == 'hover':
            test_env = HoverAviary(gui=gui,
                                   obs=obs,
                                   act=act,
                                   record=record_video,
                                   output_folder=output_folder)

            test_env_nogui = HoverAviary(obs=obs, act=act)

        elif environment == 'waypointtracking':
            test_env = WaypointTrackingAviary(gui=gui,
                                              obs=obs,
                                              act=act,
                                              record=record_video,
                                              output_folder=output_folder,
                                              training=False)

            test_env_nogui = WaypointTrackingAviary(obs=obs, act=act,training=False)


    else:
        if environment == 'hover':
            test_env = MultiHoverAviary(gui=gui,
                                            num_drones=DEFAULT_AGENTS,
                                            obs=DEFAULT_OBS,
                                            act=DEFAULT_ACT,
                                            record=record_video)
            test_env_nogui = MultiHoverAviary(num_drones=DEFAULT_AGENTS, obs=DEFAULT_OBS, act=DEFAULT_ACT)



    logger = Logger(logging_freq_hz=int(test_env.CTRL_FREQ),
                num_drones=DEFAULT_AGENTS if multiagent else 1,
                output_folder=output_folder,
                colab=colab
                )

    mean_reward, std_reward = evaluate_policy(model,
                                              test_env_nogui,
                                              n_eval_episodes=10
                                              )

    results_string = 'Mean reward: ' + str(mean_reward) + ' +- ' + str(std_reward)
    print("\n\n\n"+results_string+"\n\n")

    with open(callback_path+"mean_results.txt", "w") as file:
        file.write(results_string)

    if plot:
        obs, info = test_env.reset(seed=42, options={})
        start = time.time()
        for i in range((test_env.EPISODE_LEN_SEC+2)*test_env.CTRL_FREQ):
            action, _states = model.predict(obs,
                                            deterministic=True
                                            )
            obs, reward, terminated, truncated, info = test_env.step(action)
            obs2 = obs.squeeze()
            act2 = action.squeeze()
            print("Obs:", obs, "\tAction", action, "\tReward:", reward, "\tTerminated:", terminated, "\tTruncated:", truncated)
            
            if not multiagent:
                state = test_env._getDroneStateVector(0)
                logger.log(drone=0,
                    timestamp=i/test_env.CTRL_FREQ,
                    state=state,
                    control=np.zeros(12)
                    )

                # logger.log(drone=0,
                #     timestamp=i/test_env.CTRL_FREQ,
                #     state=np.hstack([obs2[0:3],
                #                         np.zeros(4),
                #                         obs2[3:15],
                #                         act2
                #                         ]),
                #     control=np.zeros(12)
                #     )
            else:
                for d in range(DEFAULT_AGENTS):
                    state = test_env._getDroneStateVector(d)
                    logger.log(drone=d,
                                timestamp=i/test_env.CTRL_FREQ,
                                state=state,
                                control=np.zeros(12)
                              )                
                    # logger.log(drone=d,
                    #     timestamp=i/test_env.CTRL_FREQ,
                    #     state=np.hstack([obs2[d][0:3],
                    #                         np.zeros(4),
                    #                         obs2[d][3:15],
                    #                         act2[d]
                    #                         ]),
                    #     control=np.zeros(12)
                    #     )

            test_env.render()
            print(terminated)
            sync(i, start, test_env.CTRL_TIMESTEP)
            if terminated:
                obs = test_env.reset(seed=42, options={})
        test_env.close()

    if plot and (DEFAULT_OBS == ObservationType.KIN or DEFAULT_OBS == ObservationType.KIN_V2):
        logger.plot()

        logger.save()
        logger.save_as_csv() # Optional CSV save

if __name__ == '__main__':
    #### Define and parse (optional) arguments for the script ##
    parser = argparse.ArgumentParser(description='Single agent reinforcement learning example script')
    parser.add_argument('--environment',        default=DEFAULT_ENV,           type=str,            choices=['takeoff', 'hover', 'flythrugate', 'tune', 'referencetracking','waypointtracking'], help='Task (default: hover)', metavar='')
    parser.add_argument('--algo',               default=DEFAULT_ALGO,          type=str,            choices=['a2c', 'ppo', 'sac', 'td3', 'ddpg','td3_guide','ppo_guide','sac_guide'],        help='RL agent (default: ppo)', metavar='')
    parser.add_argument('--phi',                default=DEFAULT_PHI,           type=float,          help='RL-Guide bound (default: 0.3)', metavar='')
    parser.add_argument('--obs',                default=DEFAULT_OBS,           type=ObservationType,help='Observation space (default: kin)', metavar='')
    parser.add_argument('--act',                default=DEFAULT_ACT,           type=ActionType,     help='Action space (default: one_d_rpm)', metavar='')
    parser.add_argument('--multiagent',         default=DEFAULT_MA,            type=str2bool,       help='Whether to use example LeaderFollower instead of Hover (default: False)', metavar='')
    parser.add_argument('--cpu',                default=DEFAULT_CPU,           type=int,            help='Number of training environments (default: 1)', metavar='')        
    parser.add_argument('--training_steps',     default=DEFAULT_STEPS,         type=float,            help='Number of training time steps (default: 35000)', metavar='')            
    parser.add_argument('--gui',                default=DEFAULT_GUI,           type=str2bool,       help='Whether to use PyBullet GUI (default: True)', metavar='')
    parser.add_argument('--plot',               default=DEFAULT_PLOT,          type=str2bool,       help='Whether to plot the simulation results (default: True)', metavar='')
    parser.add_argument('--record_video',       default=DEFAULT_RECORD_VIDEO,  type=str2bool,       help='Whether to record a video (default: False)', metavar='')
    parser.add_argument('--output_folder',      default=DEFAULT_OUTPUT_FOLDER, type=str,            help='Folder where to save logs (default: "results")', metavar='')
    parser.add_argument('--colab',              default=DEFAULT_COLAB,         type=bool,           help='Whether example is being run by a notebook (default: "False")', metavar='')
    ARGS = parser.parse_args()

    run(**vars(ARGS))
