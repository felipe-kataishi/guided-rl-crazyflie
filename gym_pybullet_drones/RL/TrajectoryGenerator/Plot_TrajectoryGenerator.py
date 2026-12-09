import numpy as np
import math
import argparse
import matplotlib.pyplot as plt
from gym_pybullet_drones.envs.WaypointTrackingAviary import WaypointTrackingAviary
from gym_pybullet_drones.RL.TrajectoryGenerator.TrainTrajectoryGenerator import TrainTrajectoryGenerator
from gym_pybullet_drones.RL.TrajectoryGenerator.EvalTrajectoryGenerator import EvalTrajectoryGenerator

DEFAULT_CASE = 'train'
DEFAULT_TRAJ_TYPE = 5

def run(case=DEFAULT_CASE, traj_type=DEFAULT_TRAJ_TYPE):
    ################## Plot trajectories ########################
    env = WaypointTrackingAviary()

    SIM_FREQ = env.PYB_FREQ
    EPISODE_LEN_SEC = env.EPISODE_LEN_SEC
    TRAJ_STEPS = int(SIM_FREQ * EPISODE_LEN_SEC)

    ################## Training  ################################
    
    if(case=='train'):
        TARGET_POSITION, TARGET_VELOCITY,TARGET_ACCELERATION = TrainTrajectoryGenerator(env)

        TRAJ_NAMES = ['Hover','Circle(XY)','Circle (YZ)','Circle (XZ)',
                      'Eight (XY)','Eight (YZ)','Eight (YZ)','Helical',
                      'Agg. Traj. 1','Agg. Traj. 2','Agg. Traj. 3', 'Step', 'Square','Polinomial','Multi Segments']        

    ################## Evaluation  ##############################
    elif(case=='eval'):
        TARGET_POSITION, TARGET_VELOCITY,TARGET_ACCELERATION = EvalTrajectoryGenerator(env, traj_type=traj_type)
        TRAJ_NAMES = ['Evaluation']

    t_flight = np.linspace(0,EPISODE_LEN_SEC,TRAJ_STEPS)

    #### Loop over colors and line styles ######################
    NUM_SET_TRAJ = TARGET_POSITION.shape[0]
    rows = int(np.ceil(NUM_SET_TRAJ/2))

    columns = 2 if(NUM_SET_TRAJ>1) else 1

    plt.subplots(rows, columns)
    for k in range(NUM_SET_TRAJ):
        plt.subplot(rows, columns, k+1)
        plt.plot(t_flight,TARGET_POSITION[k,:,0],label="$x$")
        plt.plot(t_flight,TARGET_POSITION[k,:,1],label="$y$")
        plt.plot(t_flight,TARGET_POSITION[k,:,2],label="$z$")
        plt.grid(True)
        if(k==NUM_SET_TRAJ-1 or k==NUM_SET_TRAJ-2):
            plt.xlabel('Time [s]')
        if(k%2 ==0):
            plt.ylabel('Pos. [m]')
        
        plt.title(TRAJ_NAMES[k])

        plt.legend(loc='upper right',frameon=True)

    plt.subplots_adjust(left=0.05, right=0.95, 
                        top=0.95, bottom=0.05, 
                        wspace=0.1, hspace=0.4)

    plt.subplots(rows, columns)
    for k in range(NUM_SET_TRAJ):
        plt.subplot(rows, columns, k+1)
        plt.plot(t_flight,TARGET_VELOCITY[k,:,0],label="$v_x$")
        plt.plot(t_flight,TARGET_VELOCITY[k,:,1],label="$v_y$")
        plt.plot(t_flight,TARGET_VELOCITY[k,:,2],label="$v_z$")
        plt.grid(True)
        if(k==NUM_SET_TRAJ-1 or k==NUM_SET_TRAJ-2):
            plt.xlabel('Time [s]')
        if(k%2 ==0):
            plt.ylabel('Vel. [m/s]')
        
        plt.title(TRAJ_NAMES[k])

        plt.legend(loc='upper right',frameon=True)

    plt.subplots_adjust(left=0.05, right=0.95, 
                        top=0.95, bottom=0.05, 
                        wspace=0.1, hspace=0.4)

    plt.subplots(rows, columns)
    for k in range(NUM_SET_TRAJ):
        plt.subplot(rows, columns, k+1)
        plt.plot(t_flight,TARGET_ACCELERATION[k,:,0],label="$a_x$")
        plt.plot(t_flight,TARGET_ACCELERATION[k,:,1],label="$a_y$")
        plt.plot(t_flight,TARGET_ACCELERATION[k,:,2],label="$a_z$")
        plt.grid(True)
        if(k==NUM_SET_TRAJ-1 or k==NUM_SET_TRAJ-2):
            plt.xlabel('Time [s]')
        if(k%2 ==0):
            plt.ylabel('Acc. [m^2/s]')
        
        plt.title(TRAJ_NAMES[k])

        plt.legend(loc='upper right',frameon=True)

    plt.subplots_adjust(left=0.05, right=0.95, 
                        top=0.95, bottom=0.05, 
                        wspace=0.1, hspace=0.4)


    ############### Draw trajectory - 3D plot #############################
    if (case=='eval'):
        fig = plt.figure();
        ax=fig.add_subplot(projection='3d');
        ax.plot(TARGET_POSITION[0,:,0],TARGET_POSITION[k,:,1],TARGET_POSITION[k,:,2],'--');
        ax.set_xlabel('X (m)')
        ax.set_ylabel('Y (m)')
        ax.set_zlabel('Z (m)')
        ax.set_title("3D Trajectory")
        ax.legend()


    plt.show()
    ############### Save trajectory #############################



    #np.save("/home/felipe/gym-pybullet-drones_I3S/gym_pybullet_drones/RL/target_position",TARGET_POSITION)
    #np.save("/home/felipe/gym-pybullet-drones_I3S/gym_pybullet_drones/RL/target_velocity",TARGET_VELOCITY)


if __name__ == '__main__':
    #### Define and parse (optional) arguments for the script ##
    parser = argparse.ArgumentParser(description='Plot TrajectoryGenerator')
    parser.add_argument('--case',        default=DEFAULT_CASE,           type=str,            choices=['train', 'eval'], help='Case (default: train)', metavar='')
    parser.add_argument('--traj_type',   default=DEFAULT_TRAJ_TYPE,      type=int, help='Trajectory type (default: 0)', metavar='')
    ARGS = parser.parse_args()

    run(**vars(ARGS))