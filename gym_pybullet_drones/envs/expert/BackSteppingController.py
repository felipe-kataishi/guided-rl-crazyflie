import math
import numpy as np
import pybullet as p
import torch as th
from scipy.spatial.transform import Rotation
from gym_pybullet_drones.utils.enums import DroneModel, Physics, ImageType
from scipy.optimize import nnls

class BackSteppingControl:
    """Backstepping control class for Crazyflies.
       Application to be used to get the PID actions
    """
    ################################################################################

    def __init__(self,
                 env):
        """Common control classes __init__ method.

        Parameters
        ----------
        drone_model : DroneModel
            The type of drone to control (detailed in an .urdf file in folder `assets`).
        g : float, optional
            The gravitational acceleration in m/s^2.

        """
        ## Get constants from the environment (Put this in the custom environment self.expert = PIDControl(self))
        ## And don't forget to import like: from gym_pybullet_drones.envs.expert.PIDController import PIDControl

        self.environment = env
        self.GRAVITY = self.environment.GRAVITY
        self.KM = self.environment.KM
        self.KF = self.environment.KF
        self.DRONE_MODEL = self.environment.DRONE_MODEL
        self.MAX_THRUST = self.environment.MAX_THRUST
        #self.acc_ref=self.environment.acc_ref # Get the reference acceleration
        self.control_timestep = env.CTRL_TIMESTEP

        self.m  = self.environment.M
        self.g  = self.environment.G
        self.Jx = self.environment.J[0,0]
        self.Jy = self.environment.J[1,1]
        self.Jz = self.environment.J[2,2]
        self.L = self.environment.L/np.sqrt(2)
           
        self.hover_force = self.m*self.g
        self.max_force_from_hover=self.m*2
        self.max_torque_x=self.Jx*640
        self.max_torque_y=self.Jy*640
        self.max_torque_z=self.Jz*500

        ## Backsteping parameters
        self.alpha_1  = 2 # phi
        self.alpha_2  = 10 # phi
        self.alpha_3  = self.alpha_1; # theta
        self.alpha_4  = self.alpha_2; # theta
        self.alpha_5  = 2; # psi
        self.alpha_6  = 2; # psi
        self.alpha_7  = 2; # z 
        self.alpha_8  = 20; # z
        self.alpha_9  = 1; # x
        self.alpha_10 = 5; # x
        self.alpha_11 = self.alpha_9; # y
        self.alpha_12 = self.alpha_10; # y

        self.PWM2RPM_SCALE = 0.2685
        self.PWM2RPM_CONST = 4070.3
        self.MIN_PWM = 20000
        self.MAX_PWM = 65535
        if self.DRONE_MODEL == DroneModel.CF2X:
            self.MIXER_MATRIX = np.array([ 
                                    [-.5, -.5, -1],
                                    [-.5,  .5,  1],
                                    [.5, .5, -1],
                                    [.5, -.5,  1]
                                    ])
        elif self.DRONE_MODEL == DroneModel.CF2P:
            self.MIXER_MATRIX = np.array([
                                    [0, -1,  -1],
                                    [+1, 0, 1],
                                    [0,  1,  -1],
                                    [-1, 0, 1]
                                    ])
        self.control_counter = 0
        #self.reset()

    ################################################################################

    def reset(self):
        """Resets the control classes.

        The previous step's and integral errors for both position and attitude are set to zero.

        """
        #### Store the last roll, pitch, and yaw ###################
        self.last_rpy = np.zeros(3)
        #### Initialized PID control variables #####################
        self.last_pos_e = np.zeros(3)
        self.integral_pos_e = np.zeros(3)
        self.last_rpy_e = np.zeros(3)
        self.integral_rpy_e = np.zeros(3)
        self.control_counter = 0

    def reset_replay(self):
        """Resets the control classes.

        The previous step's and integral errors for both position and attitude are set to zero.
        """
        #### Store the last roll, pitch, and yaw ###################
        self.last_rpy = np.zeros((self.shape_,3))
        #### Initialized PID control variables #####################
        self.last_pos_e = np.zeros((self.shape_,3))
        self.integral_pos_e = np.zeros((self.shape_,3))
        self.last_rpy_e = np.zeros((self.shape_,3))
        self.integral_rpy_e = np.zeros((self.shape_,3))

    ################################################################################

    def get_action(self,
                   obs
                   ):
        """
        Computes the PID control action (as RPMs) for a single drone.
        This methods sequentially calls `_PIDPositionControl()` and `_PIDAttitudeControl()`.
        ## Get from the obs (Check if is a tensor or not -> type(obs)==th.Tensor ) 
        Returns
        -------
        ## Output the single-rotor thrust
        ndarray
            (4,shape_)-shaped array of integers containing the single-rotor thrust to apply to each of the 4 motors.
        
        """
        idx = self.environment.step_counter

        if type(obs) == th.Tensor:
            self.shape_ = obs.shape[0]
            observation = obs.cpu().numpy()
            if(idx==0 or not hasattr(self,'last_pos_e')):
                self.reset_replay()
        else:
            observation = obs
        
        target_pos = observation[:,0,18:21]*self.environment.MAX_XY
        target_vel = observation[:,0,21:24]*self.environment.MAX_LIN_VEL

        # Position
        phi, theta, psi = observation[0,0,3]*self.environment.MAX_PITCH_ROLL, observation[0,0,4]*self.environment.MAX_PITCH_ROLL, observation[0,0,5]*np.pi
        x_dot, y_dot, z_dot = observation[0,0,6]*self.environment.MAX_LIN_VEL, observation[0,0,7]*self.environment.MAX_LIN_VEL, observation[0,0,8]*self.environment.MAX_LIN_VEL
        
        x_dot_ref, y_dot_ref, z_dot_ref = target_vel[0,0],target_vel[0,1],target_vel[0,2]
        z_7  = observation[0,0,2]*self.environment.MAX_Z #z_ref - z;
        z_8  = z_dot - z_dot_ref - self.alpha_7*z_7;
        z_9  = observation[0,0,0]*self.environment.MAX_XY #x_ref - x;
        z_10 = x_dot - x_dot_ref - self.alpha_9*z_9;
        z_11 = observation[0,0,1]*self.environment.MAX_XY #y_ref - y;
        z_12 = y_dot - y_dot_ref - self.alpha_11*z_11;

        U_1 = self.m/(np.cos(phi)*np.cos(theta))*(z_7 + self.g + self.alpha_7*(z_8 + self.alpha_7*z_7) - self.alpha_8*z_8);
        U_1 = min(max(U_1,self.hover_force-self.max_force_from_hover),self.hover_force+self.max_force_from_hover);

        u_x = -self.m/U_1*(z_9 - self.alpha_9*(z_10 + self.alpha_9*z_9) - self.alpha_10*z_10);
        u_y = -self.m/U_1*(z_11 - self.alpha_11*(z_12 + self.alpha_11*z_11) - self.alpha_12*z_12);

        u_x = min(max(u_x,-1),1);
        u_y = min(max(u_y,-1),1);

        cos_psi = np.cos(psi);
        sin_psi = np.sin(psi);
        acc_x_desired = u_x;
        acc_y_desired = u_y;

        phi_ref   = 1/U_1 *(acc_x_desired * sin_psi - acc_y_desired * cos_psi);
        theta_ref = 1/U_1 *(acc_x_desired * cos_psi + acc_y_desired * sin_psi);

        phi_ref   = min(max(phi_ref,-np.pi/3),np.pi/3);
        theta_ref = min(max(theta_ref,-np.pi/3),np.pi/3);

        #Attitude controller
        psi_ref = 0
        phi_dot, theta_dot, psi_dot = observation[0,0,9]*self.environment.MAX_ANG_VEL, observation[0,0,10]*self.environment.MAX_ANG_VEL, observation[0,0,11]*self.environment.MAX_ANG_VEL
        phi_dot_ref, theta_dot_ref, psi_dot_ref = 0, 0, 0
        z_1 = phi_ref - phi;
        z_2 = phi_dot - phi_dot_ref - self.alpha_1*z_1;
        z_3 = theta_ref - theta;
        z_4 = theta_dot - theta_dot_ref - self.alpha_3*z_3;
        z_5 = psi_ref - psi;
        z_6 = psi_dot - psi_dot_ref - self.alpha_5*z_5;

        U_2 = self.Jx/self.L*(z_1 - (self.Jy-self.Jz)/self.Jx*theta_dot*psi_dot - self.alpha_1*(z_2 + self.alpha_1*z_1) -self.alpha_2*z_2);    
        U_3 = self.Jy/self.L*(z_3 - (self.Jz-self.Jx)/self.Jy*phi_dot*psi_dot - self.alpha_3*(z_4 + self.alpha_3*z_3) - self.alpha_4*z_4)
        U_4 = self.Jz/self.L*(z_5 - (self.Jx-self.Jy)/self.Jz*phi_dot*theta_dot - self.alpha_5*(z_6 + self.alpha_5*z_5) - self.alpha_6*z_6) 

        U_2 = min(max(U_2,-self.max_torque_x),self.max_torque_x)
        U_3 = min(max(U_3,-self.max_torque_y),self.max_torque_y)
        U_4 = min(max(U_4,-self.max_torque_z),self.max_torque_z)

        u = np.array([U_1,U_2,U_3,U_4])

        B = np.multiply(u, self.environment.B_COEFF)
        sq_rpm = np.dot(self.environment.INV_A, B)

        #### NNLS if any of the desired ang vel is negative ########
        if np.min(sq_rpm) < 0:
            sol, res = nnls(self.environment.A,
                            B,
                            maxiter=3*self.environment.A.shape[1]
                            )
            sq_rpm = sol
        rpm = np.sqrt(sq_rpm)
        
        thrusts = self.KF*rpm**2
        thrusts_normalized = 8*thrusts/self.MAX_THRUST - np.ones(4)

        if type(obs) == th.Tensor:
            thrusts_normalized = th.tensor(thrusts_normalized,dtype=th.float32,device='cuda').reshape(self.shape_, 4)

        return thrusts_normalized

###################################################################################
    def get_action_unnormalized(self,
                                obs
                                ):

        """
        Computes the Backstepping control action (as RPMs) for a single drone.
        This methods sequentially calls `_PIDPositionControl()` and `_PIDAttitudeControl()`.
        ## Get from the obs (Check if is a tensor or not -> type(obs)==th.Tensor ) 
        Returns
        -------
        ## Output the single-rotor thrust
        ndarray
            (4,shape_)-shaped array of integers containing the single-rotor thrust to apply to each of the 4 motors.
        
        """
        idx = self.environment.step_counter

        if type(obs) == th.Tensor:
            self.shape_ = obs.shape[0]
            observation = obs.cpu().numpy()
            if(idx==0 or not hasattr(self,'last_pos_e')):
                self.reset_replay()
        else:
            observation = obs
        
        target_pos = observation[:,0,18:21]*self.environment.MAX_XY
        target_vel = observation[:,0,21:24]*self.environment.MAX_LIN_VEL

        # Position
        phi, theta, psi = observation[0,0,3]*self.environment.MAX_PITCH_ROLL, observation[0,0,4]*self.environment.MAX_PITCH_ROLL, observation[0,0,5]*np.pi
        x_dot, y_dot, z_dot = observation[0,0,6]*self.environment.MAX_LIN_VEL, observation[0,0,7]*self.environment.MAX_LIN_VEL, observation[0,0,8]*self.environment.MAX_LIN_VEL
        
        x_dot_ref, y_dot_ref, z_dot_ref = target_vel[0,0],target_vel[0,1],target_vel[0,2]
        z_7  = observation[0,0,2]*self.environment.MAX_Z #z_ref - z;
        z_8  = z_dot - z_dot_ref - self.alpha_7*z_7;
        z_9  = observation[0,0,0]*self.environment.MAX_XY #x_ref - x;
        z_10 = x_dot - x_dot_ref - self.alpha_9*z_9;
        z_11 = observation[0,0,1]*self.environment.MAX_XY #y_ref - y;
        z_12 = y_dot - y_dot_ref - self.alpha_11*z_11;

        U_1 = self.m/(np.cos(phi)*np.cos(theta))*(z_7 + self.g + self.alpha_7*(z_8 + self.alpha_7*z_7) - self.alpha_8*z_8);
        U_1 = min(max(U_1,self.hover_force-self.max_force_from_hover),self.hover_force+self.max_force_from_hover);

        u_x = -self.m/U_1*(z_9 - self.alpha_9*(z_10 + self.alpha_9*z_9) - self.alpha_10*z_10);
        u_y = -self.m/U_1*(z_11 - self.alpha_11*(z_12 + self.alpha_11*z_11) - self.alpha_12*z_12);

        u_x = min(max(u_x,-2),2);
        u_y = min(max(u_y,-2),2);

        cos_psi = np.cos(psi);
        sin_psi = np.sin(psi);
        acc_x_desired = 0*u_x;
        acc_y_desired = u_y;

        phi_ref   = 1/U_1 *(acc_x_desired * sin_psi - acc_y_desired * cos_psi);
        theta_ref = 1/U_1 *(acc_x_desired * cos_psi + acc_y_desired * sin_psi);

        phi_ref   = min(max(phi_ref,-np.pi/3),np.pi/3);
        theta_ref = 0*min(max(theta_ref,-np.pi/3),np.pi/3);

        #Attitude controller
        psi_ref = 0
        phi_dot, theta_dot, psi_dot = observation[0,0,9]*self.environment.MAX_ANG_VEL, observation[0,0,10]*self.environment.MAX_ANG_VEL, observation[0,0,11]*self.environment.MAX_ANG_VEL
        phi_dot_ref, theta_dot_ref, psi_dot_ref = 0, 0, 0
        z_1 = phi_ref - phi;
        z_2 = phi_dot - phi_dot_ref - self.alpha_1*z_1;
        z_3 = theta_ref - theta;
        z_4 = theta_dot - theta_dot_ref - self.alpha_3*z_3;
        z_5 = psi_ref - psi;
        z_6 = psi_dot - psi_dot_ref - self.alpha_5*z_5;

        U_2 = self.Jx/self.L*(z_1 - (self.Jy-self.Jz)/self.Jx*theta_dot*psi_dot - self.alpha_1*(z_2 + self.alpha_1*z_1) -self.alpha_2*z_2);    
        U_3 = self.Jy/self.L*(z_3 - (self.Jz-self.Jx)/self.Jy*phi_dot*psi_dot - self.alpha_3*(z_4 + self.alpha_3*z_3) - self.alpha_4*z_4)
        U_4 = self.Jz/self.L*(z_5 - (self.Jx-self.Jy)/self.Jz*phi_dot*theta_dot - self.alpha_5*(z_6 + self.alpha_5*z_5) - self.alpha_6*z_6) 

        U_2 = min(max(U_2,-self.max_torque_x),self.max_torque_x)
        U_3 = min(max(U_3,-self.max_torque_y),self.max_torque_y)
        U_4 = min(max(U_4,-self.max_torque_z),self.max_torque_z)

        u = np.array([U_1,-U_2,U_3,U_4])

        B = np.multiply(u, self.environment.B_COEFF)
        sq_rpm = np.dot(self.environment.INV_A, B)

        #### NNLS if any of the desired ang vel is negative ########
        if np.min(sq_rpm) < 0:
            sol, res = nnls(self.environment.A,
                            B,
                            maxiter=3*self.environment.A.shape[1]
                            )
            sq_rpm = sol
        rpm = np.sqrt(sq_rpm)
        
        thrusts = self.KF*rpm**2

        if type(obs) == th.Tensor:
            thrusts = th.tensor(thrusts,dtype=th.float32,device='cuda').reshape(self.shape_, 4)

        return thrusts
