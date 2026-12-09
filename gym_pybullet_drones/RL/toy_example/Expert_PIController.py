import math
import numpy as np
import pybullet as p
import torch as th
from scipy.spatial.transform import Rotation
from gym_pybullet_drones.utils.enums import DroneModel, Physics, ImageType

class ExpertPIController:
    """PI control class for toy example.
       Application to get the PI actions
    """

    ################################################################################

    def __init__(self,
                 env):
        """Common control classes __init__ method.

        """
        ## Get constants from the environment (Put this in the custom environment self.expert = PIDControl(self))
        ## And don't forget to import like: from gym_pybullet_drones.envs.expert.PIDController import PIDControl

        self.environment = env
        self.control_timestep = env.dt

        ## PID parameters
        PID_choice = 1 # Choose 1 for the "Well-tuned" PID other 0 for "Poorly tuned" PID
        
        if(PID_choice):
            self.Kp = 1.8
            self.Ki = 4
        else:
            self.Kp = 1
            self.Ki = 1
        self.control_counter = 0
        #self.reset()

    ################################################################################

    def reset(self):
        """Resets the control classes.

        The previous step's and integral errors for both position and attitude are set to zero.

        """
        #### Initialized PID control variables #####################
        self.integral_error_pos = 0
        self.control_counter = 0

    def reset_replay(self):
        """Resets the control classes.

        The previous step's and integral errors for both position and attitude are set to zero.
        """
        self.integral_error_pos = np.zeros((self.shape_))

    ################################################################################

    def get_action(self,
                   obs
                   ):
        """
        Returns
        -------
        ## Output the single-rotor thrust
        ndarray
            (1,shape_)-shaped array of integers containing the action
        """
        idx = self.environment.counter

        if type(obs) == th.Tensor:
            self.shape_ = obs.shape[0]
            observation = obs.cpu().numpy()
            if(idx==0 or not hasattr(self,'last_pos_e')):
                self.reset_replay()
            target_pos = observation[:,1]*self.environment.max_X
            cur_pos  = observation[:,0]*self.environment.max_X
        else:
            observation = obs
            target_pos = observation[1]*self.environment.max_X
            cur_pos  = observation[0]*self.environment.max_X

        error_pos  = target_pos-cur_pos    #Target position - Current position
        self.integral_error_pos = self.integral_error_pos + error_pos*self.control_timestep

        action = self.Kp*error_pos + self.Ki*self.integral_error_pos

        action = np.clip(action,-self.environment.max_action,self.environment.max_action)

        action_normalized = action/self.environment.max_action

        if type(obs) == th.Tensor:
            action_normalized = th.tensor(action_normalized,dtype=th.float32,device='cuda').reshape(self.shape_, 1)

        return action_normalized
