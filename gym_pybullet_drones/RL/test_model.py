"""Test script for RL agent problems (single and multi-agent) using Gymnasium interface.

Agents are based on `stable_baselines3`'s implementation of A2C, PPO SAC, TD3, DDPG, RL with guides.

At the end, this script runs the best model found by one of the executions of `main_learn.py`


Classes HoverAviary and MultiHoverAviary are used as learning envs for the PPO algorithm.

Example
-------
In a terminal, run as:

    $ python main_learn.py  --environment 'hover' --algo 'ppo' --cpu 1 --training_steps 6e3 --multiagent false
    $ python main_learn.py --multiagent true


environment=DEFAULT_ENV,
        algo=DEFAULT_ALGO,
        obs=DEFAULT_OBS,
        act=DEFAULT_ACT,
        cpu=DEFAULT_CPU,
        training_steps=DEFAULT_STEPS,
        observation_case=DEFAULT_OBS_CASE,
        multiagent=DEFAULT_MA,
        output_folder=DEFAULT_OUTPUT_FOLDER,
        gui=DEFAULT_GUI,
        plot=DEFAULT_PLOT,
        colab=DEFAULT_COLAB,
        record_video=DEFAULT_RECORD_VIDEO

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
from stable_baselines3.common.callbacks import EvalCallback, StopTrainingOnRewardThreshold
from stable_baselines3.common.evaluation import evaluate_policy

from gym_pybullet_drones.utils.Logger import Logger
from gym_pybullet_drones.utils.utils import sync
from gym_pybullet_drones.envs.HoverAviary import HoverAviary
from gym_pybullet_drones.envs.MultiHoverAviary import MultiHoverAviary
from gym_pybullet_drones.envs.WaypointTrackingAviary import WaypointTrackingAviary
from gym_pybullet_drones.utils.utils import sync, str2bool
from gym_pybullet_drones.utils.enums import ObservationType, ActionType

from gym_pybullet_drones.centered_td3 import CustomTD3
from gym_pybullet_drones.centered_ppo import CustomPPO
from gym_pybullet_drones.centered_sac import CustomSAC, SACPolicy
from gym_pybullet_drones.envs.expert.PIDController import PIDControl
from gym_pybullet_drones.envs.expert.LQRController import LQRControl
from gym_pybullet_drones.envs.expert.BackSteppingController import BackSteppingControl

import matplotlib.pyplot as plt

DEFAULT_GUI = True
DEFAULT_RENDER = True
DEFAULT_RECORD_VIDEO = False
DEFAULT_PLOT = True
DEFAULT_OUTPUT_FOLDER = 'results'
DEFAULT_COLAB = False
DEFAULT_EVALUATE_POLICY = False

DEFAULT_OBS = ObservationType('kin_v2')
DEFAULT_ACT = ActionType('srt') # 'srt' or 'rpm' or 'dyn' or 'ctbr' or  'pid' or 'vel' or 'one_d_rpm' or 'one_d_pid'

DEFAULT_AGENTS = 1
DEFAULT_MA = False

def run(multiagent=DEFAULT_MA,
        output_folder=DEFAULT_OUTPUT_FOLDER,
        obs = DEFAULT_OBS,
        act = DEFAULT_ACT,
        gui=DEFAULT_GUI,
        render=DEFAULT_RENDER,
        policy_eval = DEFAULT_EVALUATE_POLICY,
        plot=DEFAULT_PLOT,
        colab=DEFAULT_COLAB,
        record_video=DEFAULT_RECORD_VIDEO
        ):
    #### Load the model from file ##############################
    home_path = "/home/felipe/gym-pybullet-drones_I3S/gym_pybullet_drones/RL/callback/"

    #filename = "HOVER_Env_PPO/OBS_KIN_V2/11.27.2024_11.08.03/" # Hover 

    #filename = "WAYPOINTTRACKING_Env_PPO/OBS_KIN_V2/11.28.2024_15.57.01" # PPO without yaw penalization
    #filename = "WAYPOINTTRACKING_Env_PPO/OBS_KIN_V2/12.03.2024_11.09.28" # PPO with yaw penalization
    #filename = "WAYPOINTTRACKING_Env_PPO/OBS_KIN_V2/12.19.2024_16.50.26" # PPO with yaw, action and velocity penalization
    
    #filename = "WAYPOINTTRACKING_Env_PPO/OBS_KIN_V2/01.09.2025_15.38.03"  # PPO, 0.25*cost_action
    #filename = "WAYPOINTTRACKING_Env_PPO/OBS_KIN_V2/01.09.2025_15.39.39"  # PPO, 0.1*cost_yaw + 0.25*cost_action
    #filename = "WAYPOINTTRACKING_Env_PPO/OBS_KIN_V2/01.09.2025_16.47.49"   # PPO, 0.25*cost_yaw
    #filename = "WAYPOINTTRACKING_Env_PPO/OBS_KIN_V2/01.09.2025_17.11.47"   # PPO, 0.25*cost_yaw + 0.1*cost_action
    #filename = "WAYPOINTTRACKING_Env_PPO/OBS_KIN_V2/01.10.2025_10.49.41"

    #filename = "WAYPOINTTRACKING_Env_PPO/OBS_KIN_V2_ACT_SRT/01.22.2025_19.32.14" # Best before set trajectories,With velocity cost

    #filename = "WAYPOINTTRACKING_Env_PPO/OBS_KIN_V2_ACT_SRT/01.24.2025_19.03.57" #100 Hz, set trajectories, with velocity cost
    filename = "WAYPOINTTRACKING_Env_PPO/OBS_KIN_V2_ACT_SRT/01.24.2025_19.06.56" #60 Hz, set trajectories, with velocity cost
    # filename = "WAYPOINTTRACKING_Env_PPO/OBS_KIN_V2_ACT_SRT/01.24.2025_19.03.35" #30 Hz, set trajectories, with velocity cost    


    #filename = "WAYPOINTTRACKING_Env_PPO/OBS_KIN_V2_ACT_SRT/01.28.2025_18.08.22" #100 Hz, set trajectories + integral states, with velocity cost
    #filename = "WAYPOINTTRACKING_Env_PPO/OBS_KIN_V2_ACT_SRT/01.28.2025_18.05.34" #60 Hz, set trajectories + integral states, with velocity cost
    #filename = "WAYPOINTTRACKING_Env_PPO/OBS_KIN_V2_ACT_SRT/01.28.2025_18.07.56" #30 Hz, set trajectories + integral states, with velocity cost


    filename = "WAYPOINTTRACKING_Env_PPO/OBS_KIN_V2_ACT_SRT/02.04.2025_18.48.45" # PPO 60 Hz, set trajectories + integral states, with velocity cost
    
    #filename = "WAYPOINTTRACKING_Env_TD3/OBS_KIN_V2_ACT_SRT/02.04.2025_18.48.50" # TD3 60 Hz, set trajectories + integral states, with velocity cost
    
    #filename = "WAYPOINTTRACKING_Env_TD3_GUIDE/OBS_KIN_V2_ACT_SRT/02.05.2025_19.37.56" # TD3 Guide - Phi = 0.3 with integral error

    #filename = "WAYPOINTTRACKING_Env_TD3_GUIDE/OBS_KIN_V2_ACT_SRT/02.07.2025_12.04.37" # TD3 Guide - Phi = 0.3 without integral error


    #filename = "WAYPOINTTRACKING_Env_TD3_GUIDE/OBS_KIN_V2_ACT_SRT/02.07.2025_16.25.11" # TD3 Guide - Phi = 0.3 without integral error

    #filename = "WAYPOINTTRACKING_Env_TD3_GUIDE/OBS_KIN_V2_ACT_SRT/02.14.2025_15.17.54" # TD3 Guide - Phi = 0.5 without integral error

    #filename = "WAYPOINTTRACKING_Env_TD3_GUIDE/OBS_KIN_V2_ACT_SRT/02.06.2025_11.13.09" # TD3 Guide - Phi = 0.9

    #filename = "WAYPOINTTRACKING_Env_TD3_GUIDE/OBS_KIN_V2_ACT_SRT/02.19.2025_12.26.25" # TD3 Guide - Phi = 0.1
    
    #filename = "WAYPOINTTRACKING_Env_TD3_GUIDE/OBS_KIN_V2_ACT_SRT/02.14.2025_18.41.29" # TD3 Guide - Phi = 1.5 without integral error

    #filename = "WAYPOINTTRACKING_Env_TD3_GUIDE/OBS_KIN_V2_ACT_SRT/02.14.2025_18.42.09" # TD3 Guide - Phi = 0.6 integral error

    #filename = "WAYPOINTTRACKING_Env_TD3_GUIDE/OBS_KIN_V2_ACT_SRT/02.11.2025_10.05.00" # TD3 Guide - Phi = 0.8 without expert

    #filename ="WAYPOINTTRACKING_Env_PPO/OBS_KIN_V2_ACT_CTBR/01.13.2025_17.36.37"

    #filename = "WAYPOINTTRACKING_Env_TD3_GUIDE/OBS_KIN_V2_ACT_SRT/03.24.2025_18.15.30"  # TD3 Guide - Phi = 0.3 NN actor: [32,32]
    #filename = "WAYPOINTTRACKING_Env_TD3_GUIDE/OBS_KIN_V2_ACT_SRT/03.24.2025_18.16.43" # TD3 Guide - Phi = 0.3 NN actor: [32,15]

    #filename = "WAYPOINTTRACKING_Env_TD3_GUIDE/OBS_KIN_V2_ACT_SRT/03.27.2025_09.50.01" # TD3 Guide - Phi = 0.3 NN actor: [16,16]

    #filename = "WAYPOINTTRACKING_Env_TD3_GUIDE/OBS_KIN_V2_ACT_SRT/03.27.2025_09.51.25" # TD3 Guide - Phi = 0.3 NN actor: [16,8]

    #filename = "WAYPOINTTRACKING_Env_PPO/OBS_KIN_V2_ACT_SRT/05.17.2025_17.09.49"

    #filename = "WAYPOINTTRACKING_Env_TD3/OBS_KIN_V2_ACT_SRT/05.26.2025_10.20.56"

    #filename = "WAYPOINTTRACKING_Env_PPO/OBS_KIN_V2_ACT_SRT/06.10.2025_09.59.06" 
    
    #filename = "WAYPOINTTRACKING_Env_PPO/OBS_KIN_SIMPLE_ACT_CTBR/06.05.2025_10.17.28"
    #filename = "WAYPOINTTRACKING_Env_TD3/OBS_KIN_SIMPLE_ACT_CTBR/06.05.2025_11.28.08"
    #filename = "WAYPOINTTRACKING_Env_PPO/OBS_KIN_V2_ACT_CTBR/06.05.2025_15.10.05"
    
    ##filename = "WAYPOINTTRACKING_Env_TD3_GUIDE/OBS_KIN_V2_ACT_SRT/05.26.2025_10.24.47/"
    #filename ="WAYPOINTTRACKING_Env_PPO/OBS_KIN_SIMPLE_ACT_CTBR/06.12.2025_18.50.38"
    #filename ="WAYPOINTTRACKING_Env_TD3/OBS_KIN_SIMPLE_ACT_CTBR/06.12.2025_18.50.39"
    #filename = "WAYPOINTTRACKING_Env_PPO/OBS_KIN_V2_ACT_CTBR/06.13.2025_10.16.12"

    # filename = "WAYPOINTTRACKING_Env_PPO_GUIDE/OBS_KIN_V2_ACT_SRT/06.25.2025_14.51.04"
    # filename = "WAYPOINTTRACKING_Env_PPO_GUIDE/OBS_KIN_V2_ACT_SRT/07.04.2025_15.50.01"
    #filename = "WAYPOINTTRACKING_Env_PPO_GUIDE/OBS_KIN_V2_ACT_SRT/08.11.2025_17.51.13"
    #filename ="WAYPOINTTRACKING_Env_TD3_GUIDE/OBS_KIN_V2_ACT_SRT/PHI_0_1/09.10.2025_12.54.02"

    filename ="WAYPOINTTRACKING_Env_SAC_GUIDE/OBS_KIN_V2_ACT_SRT/PHI_0_3/01.15.2026_17.27.04/"

    ## LQR 
    filename ="WAYPOINTTRACKING_Env_TD3_GUIDE_LQR/OBS_KIN_V2_ACT_SRT/PHI_0_3/01.27.2026_16.41.33/"

    environment  = filename.split("_")[0].lower()
    
    algo = filename.split("_")[2].split("/")[0].lower()

    if(filename.split("_")[3].split("/")[0].lower() == 'guide'):
        algo = algo + '_guide'

    if os.path.isfile(home_path+filename+'/best_model.zip'):
        path = home_path+filename+'/best_model.zip'
    else:
        print("[ERROR]: no model under the specified path", home_path+filename)
    
    if algo == 'a2c':
        model = A2C.load(path)
    if algo == 'ppo':
        model = PPO.load(path)
    if algo == 'sac':
        model = SAC.load(path)
    if algo == 'td3':
        model = TD3.load(path)
    if algo == 'ddpg':
        model = DDPG.load(path)
    if algo == 'td3_guide':
        model = CustomTD3.load(path)
    if algo == 'ppo_guide':
        model = CustomPPO.load(path)
    if algo == 'sac_guide':
        model = CustomSAC.load(path)


    #### Show (and record a video of) the model's performance ##
    output_folder = "/home/felipe/gym-pybullet-drones_I3S/gym_pybullet_drones/RL/results/" + filename 
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    if not multiagent:
        if environment == 'hover':
            test_env = HoverAviary(gui=gui,
                                   obs=obs,
                                   act=act,
                                   record=record_video,
                                   output_folder=output_folder)
            test_env_nogui = HoverAviary(obs=DEFAULT_OBS, act=act)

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
                                            obs=obs,
                                            act=act,
                                            record=record_video)
            test_env_nogui = MultiHoverAviary(num_drones=DEFAULT_AGENTS, obs=obs, act=act)


    if algo == 'td3_guide' or algo == 'ppo_guide' or algo == 'sac_guide':
        test_env_nogui.reset() # To initialize the Target/Reference position
        #model.policy.local_expert = PIDControl(test_env_nogui)
        model.policy.local_expert = LQRControl(test_env_nogui)
        #model.policy.local_expert = BackSteppingControl(test_env_nogui)

    logger = Logger(logging_freq_hz=int(test_env.CTRL_FREQ),
                num_drones=DEFAULT_AGENTS if multiagent else 1,
                output_folder=output_folder,
                colab=colab
                )
    if(policy_eval):
        mean_reward, std_reward = evaluate_policy(model,
                                                  test_env_nogui,
                                                  n_eval_episodes=10,
                                                  )

        results_string = 'Mean reward: ' + str(mean_reward) + ' +- ' + str(std_reward)
        print("\n\n\n"+results_string+"\n\n")
        input("Press Enter to continue...")

    if algo == 'td3_guide':# or algo == 'ppo_guide':
        test_env.reset() # To initialize the Target/Reference position
        # model.policy.local_expert = PIDControl(test_env)
        # test_env.expert = PIDControl(test_env)
        model.policy.local_expert = LQRControl(test_env)
        test_env.expert = LQRControl(test_env)
        #model.policy.local_expert = BackSteppingControl(test_env)
        #test_env.expert = BackSteppingControl(test_env)
        model.policy.set_return_actions(True)
    if algo == 'ppo_guide':
        test_env.reset() # To initialize the Target/Reference position
        model.policy.local_expert = PIDControl(test_env)
        #model.policy.local_expert = BackSteppingControl(test_env)

    if algo == 'sac_guide':# or algo == 'ppo_guide':
        test_env.reset() # To initialize the Target/Reference position
        # model.policy.local_expert = PIDControl(test_env)
        # test_env.expert = PIDControl(test_env)
        model.policy.local_expert = LQRControl(test_env)
        test_env.expert = LQRControl(test_env)
        #model.policy.local_expert = BackSteppingControl(test_env)
        #test_env.expert = BackSteppingControl(test_env)
        model.policy.set_return_actions(True)

    obs, info = test_env.reset(seed=42, options={})
    start = time.time()

    

    if (algo == 'td3_guide'):#or algo == 'ppo_guide'): 
        guide_action = []
        RL_action = []

    if (algo == 'sac_guide'):#or algo == 'ppo_guide'): 
        guide_action = []
        RL_action = []
     
    for i in range((test_env.EPISODE_LEN_SEC)*test_env.CTRL_FREQ):
        action, _states = model.predict(obs,
                                        deterministic=True
                                        )
        if (algo == 'td3_guide') or (algo == 'sac_guide'): 
            guide_action.append(model.policy.guide_action[0])
            RL_action.append(model.policy.RL_action[0])

        obs, reward, terminated, truncated, info = test_env.step(action)


        # obs2 = obs.squeeze()
        # if(i>1550):
        #     act2 = action.squeeze()

        # print("Obs:", obs, "\tAction", action, "\tReward:", reward, "\tTerminated:", terminated, "\tTruncated:", truncated)
        
        if not multiagent:
            state = test_env._getDroneStateVector(0)
            logger.log(drone=0,
                timestamp=i/test_env.CTRL_FREQ,
                state=state,
                control=np.zeros(12)
                )
        else:
            for d in range(DEFAULT_AGENTS):
                state = test_env._getDroneStateVector(d)
                logger.log(drone=d,
                            timestamp=i/test_env.CTRL_FREQ,
                            state=state,
                            control=np.zeros(12)
                          )                
        if(render):          
            test_env.render()

        #print(terminated)
        
        sync(i, start, test_env.CTRL_TIMESTEP)
        if terminated:# or truncated:
            obs, info = test_env.reset(seed=42, options={})
    test_env.close()

    #### Plot the simulation results ###########################

    factor = test_env.PYB_STEPS_PER_CTRL# Downsampling the target position

    print("Mean position error = " + str(np.mean(np.sqrt(np.square(logger.states[0, 0, :]-test_env.TARGET_POSITION[::factor,0])
                                        + np.square(logger.states[0, 1, :]-test_env.TARGET_POSITION[::factor,1])
                                        + np.square(logger.states[0, 2, :]-test_env.TARGET_POSITION[::factor,2])))))


    plt.subplots(2,1)
    plt.subplot(2,1,1)
    t = np.arange(0, logger.timestamps.shape[1]/logger.LOGGING_FREQ_HZ, 1/logger.LOGGING_FREQ_HZ)
    

    plt.plot(t,logger.states[0, 0, :],'b',label="$x$")
    plt.plot(t,test_env.TARGET_POSITION[::factor,0],"b--",label="$x_{TARGET}$")

    plt.plot(t,logger.states[0, 1, :],'r',label="$y$")
    plt.plot(t,test_env.TARGET_POSITION[::factor,1],"r--",label="$y_{TARGET}$")

    plt.plot(t,logger.states[0, 2, :],'k',label="$z$")
    plt.plot(t,test_env.TARGET_POSITION[::factor,2],"k--",label="$z_{TARGET}$")
    plt.grid()
    plt.legend()
    plt.ylabel("Pos. [m]")
    plt.title("Position")

    plt.subplot(2,1,2)

    plt.plot(t,logger.states[0, 0, :]-test_env.TARGET_POSITION[::factor,0],'b',label="$err_x$")
    plt.plot(t,logger.states[0, 1, :]-test_env.TARGET_POSITION[::factor,1],'r',label="$err_y$")
    plt.plot(t,logger.states[0, 2, :]-test_env.TARGET_POSITION[::factor,2],'k',label="$err_z$")
    plt.grid()
    plt.legend()
    plt.ylabel("Pos. [m]")
    plt.xlabel("Time [s]")
    plt.title("Error position")

    fig = plt.figure();
    ax=fig.add_subplot(projection='3d');
    ax.plot(test_env.TARGET_POSITION[:,0],test_env.TARGET_POSITION[:,1],test_env.TARGET_POSITION[:,2],'--');
    ax.plot(logger.states[0, 0, :],logger.states[0, 1, :],logger.states[0, 2, :])
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_zlabel('Z (m)')
    ax.set_title("3D - PID 'well' tuned - Circle Traj. Tracking")
    ax.legend()

    # fig = plt.figure();
    # ax=fig.add_subplot(projection='3d');
    # ax.plot(test_env.TARGET_POSITION[:,0],test_env.TARGET_POSITION[:,1],test_env.TARGET_POSITION[:,2],'--');
    # ax.plot(logger.states[0, 0, :],logger.states[0, 1, :],logger.states[0, 2, :])
    # ax.set_xlabel('X (m)')
    # ax.set_ylabel('Y (m)')
    # ax.set_zlabel('Z (m)')
    # ax.set_title("3D Traj. Tracking")
    # ax.legend()

    # If RL+guide case, plot both actions (RL and Guide)
    if (algo == 'td3_guide') or (algo == 'sac_guide'):
        # Normalized actions
        guide_action = np.array(guide_action)
        RL_action    = np.array(RL_action)
        Phi = model.policy.actor.phi
        # Guide and RL
        plt.subplots(4,1)
        plt.subplot(4,1,1)
        plt.plot(t,guide_action[:, 0],'b',label="$Guide$"); plt.plot(t,RL_action[:, 0],'r',label="$RL$")
        plt.grid(); plt.legend(); plt.ylabel("Action []"); plt.title("Action 0")

        plt.subplot(4,1,2)
        plt.plot(t,guide_action[:, 1],'b',label="$Guide$"); plt.plot(t,RL_action[:, 1],'r',label="$RL$")
        plt.grid(); plt.legend(); plt.ylabel("Action []"); plt.title("Action 1")

        plt.subplot(4,1,3)
        plt.plot(t,guide_action[:, 2],'b',label="$Guide$"); plt.plot(t,RL_action[:, 2],'r',label="$RL$")
        plt.grid(); plt.legend(); plt.ylabel("Action []"); plt.title("Action 2")

        plt.subplot(4,1,4)
        plt.plot(t,guide_action[:, 3],'b',label="$Guide$"); plt.plot(t,RL_action[:, 3],'r',label="$RL$")
        plt.grid(); plt.legend(); plt.ylabel("Action []"); plt.title("Action 3")

        # Guide + RL
        plt.subplots(4,1)
        plt.subplot(4,1,1)
        plt.plot(t,guide_action[:, 0]+RL_action[:, 0],'b',label="$Guide+RL$");
        plt.plot(t,guide_action[:, 0]+Phi,'k--',label="$Guide+\Phi$");plt.plot(t,guide_action[:, 0]-Phi,'k--',label="$Guide-\Phi$")
        plt.grid(); plt.legend(); plt.ylabel("Action []"); plt.title("Action 0")

        plt.subplot(4,1,2)
        plt.plot(t,guide_action[:, 1]+RL_action[:, 1],'b',label="$Guide+RL$");
        plt.plot(t,guide_action[:, 1]+Phi,'k--',label="$Guide+\Phi$");plt.plot(t,guide_action[:, 1]-Phi,'k--',label="$Guide-\Phi$")
        plt.grid(); plt.legend(); plt.ylabel("Action []"); plt.title("Action 1")

        plt.subplot(4,1,3)
        plt.plot(t,guide_action[:, 2]+RL_action[:, 2],'b',label="$Guide+RL$");
        plt.plot(t,guide_action[:, 2]+Phi,'k--',label="$Guide+\Phi$");plt.plot(t,guide_action[:, 2]-Phi,'k--',label="$Guide-\Phi$")
        plt.grid(); plt.legend(); plt.ylabel("Action []"); plt.title("Action 2")

        plt.subplot(4,1,4)
        plt.plot(t,guide_action[:, 3]+RL_action[:, 3],'b',label="$Guide+RL$");
        plt.plot(t,guide_action[:, 3]+Phi,'k--',label="$Guide+\Phi$");plt.plot(t,guide_action[:, 3]-Phi,'k--',label="$Guide-\Phi$")
        plt.grid(); plt.legend(); plt.ylabel("Action []"); plt.title("Action 3")


    if plot:
        logger.plot()
        #logger.save()
        #logger.save_as_csv() # Optional CSV save

if __name__ == '__main__':
    #### Define and parse (optional) arguments for the script ##
    parser = argparse.ArgumentParser(description='Single agent reinforcement learning example script')
    parser.add_argument('--multiagent',         default=DEFAULT_MA,            type=str2bool,       help='Whether to use example LeaderFollower instead of Hover (default: False)', metavar='')
    parser.add_argument('--gui',                default=DEFAULT_GUI,           type=str2bool,       help='Whether to use PyBullet GUI (default: True)', metavar='')
    parser.add_argument('--render',             default=DEFAULT_RENDER,        type=str2bool,       help='Whether to print timestep data  (default: True)', metavar='')
    parser.add_argument('--policy_eval',        default=DEFAULT_EVALUATE_POLICY,type=str2bool,      help='Whether to evaluate policy  (default: True)', metavar='')
    parser.add_argument('--plot',               default=DEFAULT_PLOT,          type=str2bool,       help='Whether to plot the simulation results (default: True)', metavar='')
    parser.add_argument('--record_video',       default=DEFAULT_RECORD_VIDEO,  type=str2bool,       help='Whether to record a video (default: False)', metavar='')
    parser.add_argument('--output_folder',      default=DEFAULT_OUTPUT_FOLDER, type=str,            help='Folder where to save logs (default: "results")', metavar='')
    parser.add_argument('--colab',              default=DEFAULT_COLAB,         type=bool,           help='Whether example is being run by a notebook (default: "False")', metavar='')
    ARGS = parser.parse_args()

    run(**vars(ARGS))
