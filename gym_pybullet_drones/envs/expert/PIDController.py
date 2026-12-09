import math
import numpy as np
import pybullet as p
import torch as th
from scipy.spatial.transform import Rotation
from gym_pybullet_drones.utils.enums import DroneModel, Physics, ImageType

class PIDControl:
    """PID control class for Crazyflies.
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

        ## PID parameters
        PID_choice = 1 # Choose 1 for the "Well-tuned" PID other 0 for "Poorly tuned" PID
        
        if(PID_choice):
            self.P_COEFF_FOR = np.array([.45, .45, 1])
            self.I_COEFF_FOR = np.array([.03, .03, .03])
            self.D_COEFF_FOR = np.array([.1, .1, .45])
            self.P_COEFF_TOR = np.array([70000., 70000., 60000.])
            self.I_COEFF_TOR = np.array([.0, .0, 500.])
            self.D_COEFF_TOR = np.array([20000., 20000., 12000.])
        else:
            self.P_COEFF_FOR = np.array([.4, .4, 1.25])
            self.I_COEFF_FOR = np.array([.05, .05, .05])
            self.D_COEFF_FOR = np.array([.2, .2, .5])
            self.P_COEFF_TOR = np.array([70000., 70000., 60000.])
            self.I_COEFF_TOR = np.array([.0, .0, 500.])
            self.D_COEFF_TOR = np.array([20000., 20000., 12000.])
            # self.P_COEFF_FOR = np.array([.4, .4, 1.25])
            # self.I_COEFF_FOR = np.array([.1, .1, .1])
            # self.D_COEFF_FOR = np.array([.6, .6, .7])
            # self.P_COEFF_TOR = np.array([65000., 65000., 65000.])
            # self.I_COEFF_TOR = np.array([.0, .0, 500.])
            # self.D_COEFF_TOR = np.array([18000., 18000., 11000.])
            # self.P_COEFF_FOR = 0*np.array([.3, .2, 0.8])
            # self.I_COEFF_FOR = 0*np.array([.2, .2, .2])
            # self.D_COEFF_FOR = 0*np.array([.9, .9, .8])
            # self.P_COEFF_TOR = 0*np.array([60000., 60000., 60000.])
            # self.I_COEFF_TOR = 0*np.array([.0, .0, 500.])
            # self.D_COEFF_TOR = 0*np.array([16000., 16000., 10000.])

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
            self.shape_ = 1
        target_pos = observation[:,0,18:21]*self.environment.MAX_XY
        target_vel = observation[:,0,21:24]*self.environment.MAX_LIN_VEL

        #cur_pos  = target_pos-observation[:,0,0:3][:]*self.environment.MAX_XY
        error_pos  = observation[:,0,0:3][:]*self.environment.MAX_XY #Target position - Current position
        
        cur_rpy = observation[:,0,3:6]*np.array([self.environment.MAX_PITCH_ROLL,self.environment.MAX_PITCH_ROLL,np.pi])
        cur_quat = np.array([p.getQuaternionFromEuler(cur_rpy[k])
                             for k in range(self.shape_)])
        #cur_quat = np.array([p.getQuaternionFromEuler(observation[:,0,3:6][k]*np.array([self.environment.MAX_PITCH_ROLL,self.environment.MAX_PITCH_ROLL,np.pi])) 
        #                     for k in range(self.shape_)])
        cur_vel = observation[:,0,6:9][:]*self.environment.MAX_LIN_VEL
        cur_ang_vel = observation[:,0,9:12][:]*self.environment.MAX_ANG_VEL

        target_rpy=np.zeros(3)
        
        target_rpy_rates=np.zeros(3)

        thrust, computed_target_rpy, pos_e = self._PIDPositionControl(self.control_timestep,
                                                                         error_pos,
                                                                         cur_quat,
                                                                         cur_vel,
                                                                         target_pos,
                                                                         target_rpy,
                                                                         target_vel
                                                                         )
        rpm = self._PIDAttitudeControl(self.control_timestep,
                                          thrust,
                                          cur_quat,
                                          cur_rpy,
                                          computed_target_rpy,
                                          target_rpy_rates
                                          )
        #cur_rpy = p.getEulerFromQuaternion(cur_quat)

        thrusts = self.KF*rpm**2
        thrusts_normalized = 8*thrusts/self.MAX_THRUST - np.ones(4)

        if type(obs) == th.Tensor:
            thrusts_normalized = th.tensor(thrusts_normalized,dtype=th.float32,device='cuda').reshape(self.shape_, 4)

        return thrusts_normalized

    ######### Before adding target position and velocity to the observation space
    # def get_action(self,
    #                obs
    #                ):
    #     """
    #     Computes the PID control action (as RPMs) for a single drone.
    #     This methods sequentially calls `_PIDPositionControl()` and `_PIDAttitudeControl()`.
    #     ## Get from the obs (Check if is a tensor or not -> type(obs)==th.Tensor ) 
    #     Returns
    #     -------
    #     ## Output the single-rotor thrust
    #     ndarray
    #         (4,shape_)-shaped array of integers containing the single-rotor thrust to apply to each of the 4 motors.
        
    #     """
    #     idx = self.environment.step_counter

    #     if type(obs) == th.Tensor:
    #         self.shape_ = obs.shape[0]
    #         observation = obs.cpu().numpy()
    #         if(idx==0 or not hasattr(self,'last_pos_e')):
    #             self.reset_replay()
    #     else:
    #         exit()
        
    #     target_pos = self.environment.TARGET_POSITION[min(idx,self.environment.TARGET_POSITION.shape[0]-1),:]

    #     #cur_pos  = target_pos-observation[:,0,0:3][:]*self.environment.MAX_XY
    #     error_pos  = observation[:,0,0:3][:]*self.environment.MAX_XY #Target position - Current position
        
    #     cur_rpy = observation[:,0,3:6]*np.array([self.environment.MAX_PITCH_ROLL,self.environment.MAX_PITCH_ROLL,np.pi])
    #     cur_quat = np.array([p.getQuaternionFromEuler(cur_rpy[k])
    #                          for k in range(self.shape_)])
    #     #cur_quat = np.array([p.getQuaternionFromEuler(observation[:,0,3:6][k]*np.array([self.environment.MAX_PITCH_ROLL,self.environment.MAX_PITCH_ROLL,np.pi])) 
    #     #                     for k in range(self.shape_)])
    #     cur_vel = observation[:,0,6:9][:]*self.environment.MAX_LIN_VEL
    #     cur_ang_vel = observation[:,0,9:12][:]*self.environment.MAX_ANG_VEL

    #     target_rpy=np.zeros(3)
    #     target_vel=self.environment.TARGET_VELOCITY[min(idx,self.environment.TARGET_POSITION.shape[0]-1),:]
    #     target_rpy_rates=np.zeros(3)

    #     thrust, computed_target_rpy, pos_e = self._PIDPositionControl(self.control_timestep,
    #                                                                      error_pos,
    #                                                                      cur_quat,
    #                                                                      cur_vel,
    #                                                                      target_pos,
    #                                                                      target_rpy,
    #                                                                      target_vel
    #                                                                      )
    #     rpm = self._PIDAttitudeControl(self.control_timestep,
    #                                       thrust,
    #                                       cur_quat,
    #                                       cur_rpy,
    #                                       computed_target_rpy,
    #                                       target_rpy_rates
    #                                       )

    #     thrusts = self.KF*rpm**2
    #     thrusts_normalized = 8*thrusts/self.MAX_THRUST - np.ones(4)

    #     if type(obs) == th.Tensor:
    #         thrusts_normalized = th.tensor(thrusts_normalized,dtype=th.float32,device='cuda').reshape(self.shape_, 4)

    #     return thrusts_normalized


    ################################################################################

    def _PIDPositionControl(self,
                               control_timestep,
                               error_pos,
                               cur_quat,
                               cur_vel,
                               target_pos,
                               target_rpy,
                               target_vel
                               ):
        """CF2.x PID position control.
        """
        
        cur_rotation = np.array([np.array(p.getMatrixFromQuaternion(cur_quat[k])).reshape(3, 3)
                                 for k in range(self.shape_)])
        pos_e = error_pos
        vel_e = target_vel - cur_vel
        self.integral_pos_e = self.integral_pos_e + pos_e*control_timestep
        self.integral_pos_e = np.clip(self.integral_pos_e, -2., 2.)
        self.integral_pos_e[:,2] = np.clip(self.integral_pos_e[:,2], -0.15, .15)
        #### PID target thrust #####################################
        target_thrust = np.multiply(self.P_COEFF_FOR, pos_e) \
                        + np.multiply(self.I_COEFF_FOR, self.integral_pos_e) \
                        + np.multiply(self.D_COEFF_FOR, vel_e) + np.array([0, 0, self.GRAVITY])
        scalar_thrust = np.array([max(0., np.dot(target_thrust[k], cur_rotation[k,:,2].T)) for k in range(self.shape_)])
        thrust = (np.sqrt(scalar_thrust / (4*self.KF)) - self.PWM2RPM_CONST) / self.PWM2RPM_SCALE
        target_z_ax = np.array([target_thrust[k] / np.linalg.norm(target_thrust[k]) for k in range(self.shape_)])
        target_x_c = np.array([math.cos(target_rpy[2]), math.sin(target_rpy[2]), 0])
        target_y_ax = np.array([np.cross(target_z_ax[k], target_x_c) / np.linalg.norm(np.cross(target_z_ax[k], target_x_c))for k in range(self.shape_)])
        target_x_ax = np.cross(target_y_ax, target_z_ax)
        target_rotation = np.array([(np.vstack([target_x_ax[k], target_y_ax[k], target_z_ax[k]])).transpose() for k in range(self.shape_)])
        #### Target rotation #######################################
        target_euler = (Rotation.from_matrix(target_rotation)).as_euler('XYZ', degrees=False)
        if np.any(np.abs(target_euler) > math.pi):
            print("\n[ERROR] ctrl it", self.control_counter, "in Control._dslPIDPositionControl(), values outside range [-pi,pi]")
        return thrust, target_euler, pos_e
    
    ################################################################################

    def _PIDAttitudeControl(self,
                               control_timestep,
                               thrust,
                               cur_quat,
                               cur_rpy,
                               target_euler,
                               target_rpy_rates
                               ):
        """CF2.x PID attitude control.
        """
        cur_rotation = np.array([np.array(p.getMatrixFromQuaternion(cur_quat[k])).reshape(3, 3)
                                 for k in range(self.shape_)])
        cur_rpy = cur_rpy
        #target_quat = (Rotation.from_euler('XYZ', target_euler, degrees=False)).as_quat()
        #w,x,y,z = target_quat
        #target_rotation = (Rotation.from_quat([w, x, y, z])).as_matrix()
        target_rotation = (Rotation.from_euler('XYZ', target_euler, degrees=False)).as_matrix()
        rot_matrix_e = np.array([np.dot((target_rotation[k].transpose()),cur_rotation[k]) - np.dot(cur_rotation[k].transpose(),target_rotation[k])
                                 for k in range(self.shape_)])
        
        rot_e = np.array([np.array([rot_matrix_e[k,2, 1], rot_matrix_e[k,0, 2], rot_matrix_e[k,1, 0]])
                          for k in range(self.shape_)])
        
        rpy_rates_e = target_rpy_rates - (cur_rpy - self.last_rpy)/control_timestep
        self.last_rpy = cur_rpy
        self.integral_rpy_e = self.integral_rpy_e - rot_e*control_timestep
        self.integral_rpy_e = np.clip(self.integral_rpy_e, -1500., 1500.)
        self.integral_rpy_e[:,0:2] = np.clip(self.integral_rpy_e[:,0:2], -1., 1.)
        #### PID target torques ####################################
        target_torques = - np.multiply(self.P_COEFF_TOR, rot_e) \
                         + np.multiply(self.D_COEFF_TOR, rpy_rates_e) \
                         + np.multiply(self.I_COEFF_TOR, self.integral_rpy_e)
        target_torques = np.clip(target_torques, -3200, 3200)
        pwm = np.array([thrust[k] + np.dot(self.MIXER_MATRIX, target_torques[k]) for k in range(self.shape_)])
        pwm = np.clip(pwm, self.MIN_PWM, self.MAX_PWM)
        return self.PWM2RPM_SCALE * pwm + self.PWM2RPM_CONST


###################################################################################
    def get_action_unnormalized(self,
                                obs
                                ):
        """
        Computes the PID control action (as RPMs) for a single drone.
        """

        self.control_counter += 1

        state = self.environment._getDroneStateVector(0)

        cur_pos = state[0:3] 
        cur_quat = state[3:7]
        cur_vel = state[10:13]
        cur_ang_vel = state[13:16] 

        idx = self.environment.step_counter
        target_pos = self.environment.TARGET_POSITION[min(idx,self.environment.TARGET_POSITION.shape[0]-1),:]
        target_rpy=np.zeros(3)
        target_vel= self.environment.TARGET_VELOCITY[min(idx,self.environment.TARGET_POSITION.shape[0]-1),:]
        target_rpy_rates=np.zeros(3)

        thrust, computed_target_rpy, pos_e = self._PIDPositionControl_unormalized(self.control_timestep,
                                                                                  cur_pos,
                                                                                  cur_quat,
                                                                                  cur_vel,
                                                                                  target_pos,
                                                                                  target_rpy,
                                                                                  target_vel
                                                                                )
        rpm = self._PIDAttitudeControl_unormalized(self.control_timestep,
                                                   thrust,
                                                   cur_quat,
                                                   computed_target_rpy,
                                                   target_rpy_rates
                                                  )
        #cur_rpy = p.getEulerFromQuaternion(cur_quat)

        thrusts = self.KF*rpm**2

        return thrusts
    
        #return rpm, pos_e, computed_target_rpy[2] - cur_rpy[2]

    ################################################################################

    def _PIDPositionControl_unormalized(self,
                               control_timestep,
                               cur_pos,
                               cur_quat,
                               cur_vel,
                               target_pos,
                               target_rpy,
                               target_vel
                               ):
        """CF2.x PID position control.
        """
        
        cur_rotation = np.array(p.getMatrixFromQuaternion(cur_quat)).reshape(3, 3)
        pos_e = target_pos - cur_pos
        vel_e = target_vel - cur_vel
        self.integral_pos_e = self.integral_pos_e + pos_e*control_timestep
        self.integral_pos_e = np.clip(self.integral_pos_e, -2., 2.)
        self.integral_pos_e[2] = np.clip(self.integral_pos_e[2], -0.15, .15)
        #### PID target thrust #####################################
        target_thrust = np.multiply(self.P_COEFF_FOR, pos_e) \
                        + np.multiply(self.I_COEFF_FOR, self.integral_pos_e) \
                        + np.multiply(self.D_COEFF_FOR, vel_e) + np.array([0, 0, self.GRAVITY])
        scalar_thrust = max(0., np.dot(target_thrust, cur_rotation[:,2]))
        thrust = (math.sqrt(scalar_thrust / (4*self.KF)) - self.PWM2RPM_CONST) / self.PWM2RPM_SCALE
        target_z_ax = target_thrust / np.linalg.norm(target_thrust)
        target_x_c = np.array([math.cos(target_rpy[2]), math.sin(target_rpy[2]), 0])
        target_y_ax = np.cross(target_z_ax, target_x_c) / np.linalg.norm(np.cross(target_z_ax, target_x_c))
        target_x_ax = np.cross(target_y_ax, target_z_ax)
        target_rotation = (np.vstack([target_x_ax, target_y_ax, target_z_ax])).transpose()
        #### Target rotation #######################################
        target_euler = (Rotation.from_matrix(target_rotation)).as_euler('XYZ', degrees=False)
        if np.any(np.abs(target_euler) > math.pi):
            print("\n[ERROR] ctrl it", self.control_counter, "in Control._dslPIDPositionControl(), values outside range [-pi,pi]")
        return thrust, target_euler, pos_e
    
    ################################################################################

    def _PIDAttitudeControl_unormalized(self,
                               control_timestep,
                               thrust,
                               cur_quat,
                               target_euler,
                               target_rpy_rates
                               ):
        """CF2.x PID attitude control.
        """
        cur_rotation = np.array(p.getMatrixFromQuaternion(cur_quat)).reshape(3, 3)
        cur_rpy = np.array(p.getEulerFromQuaternion(cur_quat))
        target_quat = (Rotation.from_euler('XYZ', target_euler, degrees=False)).as_quat()
        w,x,y,z = target_quat
        target_rotation = (Rotation.from_quat([w, x, y, z])).as_matrix()
        rot_matrix_e = np.dot((target_rotation.transpose()),cur_rotation) - np.dot(cur_rotation.transpose(),target_rotation)
        rot_e = np.array([rot_matrix_e[2, 1], rot_matrix_e[0, 2], rot_matrix_e[1, 0]]) 
        rpy_rates_e = target_rpy_rates - (cur_rpy - self.last_rpy)/control_timestep
        self.last_rpy = cur_rpy
        self.integral_rpy_e = self.integral_rpy_e - rot_e*control_timestep
        self.integral_rpy_e = np.clip(self.integral_rpy_e, -1500., 1500.)
        self.integral_rpy_e[0:2] = np.clip(self.integral_rpy_e[0:2], -1., 1.)
        #### PID target torques ####################################
        target_torques = - np.multiply(self.P_COEFF_TOR, rot_e) \
                         + np.multiply(self.D_COEFF_TOR, rpy_rates_e) \
                         + np.multiply(self.I_COEFF_TOR, self.integral_rpy_e)
        target_torques = np.clip(target_torques, -3200, 3200)
        pwm = thrust + np.dot(self.MIXER_MATRIX, target_torques)
        pwm = np.clip(pwm, self.MIN_PWM, self.MAX_PWM)
        return self.PWM2RPM_SCALE * pwm + self.PWM2RPM_CONST