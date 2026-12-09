import math
import numpy as np
import pybullet as p
from scipy.spatial.transform import Rotation

from gym_pybullet_drones.control.BaseControl import BaseControl
from gym_pybullet_drones.utils.enums import DroneModel

class AttitudeRatePIDControl(BaseControl):
    """PID Attitude Rate PID control class for Crazyflies.
    """

    ################################################################################

    def __init__(self,
                 drone_model: DroneModel,
                 g: float=9.8
                 ):
        """Common control classes __init__ method.

        Parameters
        ----------
        drone_model : DroneModel
            The type of drone to control (detailed in an .urdf file in folder `assets`).
        g : float, optional
            The gravitational acceleration in m/s^2.

        """
        super().__init__(drone_model=drone_model, g=g)
        if self.DRONE_MODEL != DroneModel.CF2X and self.DRONE_MODEL != DroneModel.CF2P:
            print("[ERROR] in DSLPIDControl.__init__(), DSLPIDControl requires DroneModel.CF2X or DroneModel.CF2P")
            exit()

        self.MAX_RPM = np.sqrt((self.THRUST2WEIGHT_RATIO*self.GRAVITY) / (4*self.KF))
        
        if self.DRONE_MODEL == DroneModel.CF2X:
            self.MAX_XY_TORQUE = (2*self.L*self.KF*self.MAX_RPM**2)/np.sqrt(2)
        elif self.DRONE_MODEL == DroneModel.CF2P:
            self.MAX_XY_TORQUE = (self.L*self.KF*self.MAX_RPM**2)

        self.MAX_Z_TORQUE = (2*self.KM*self.MAX_RPM**2)

        self.MAX_TORQUE =  np.array([self.MAX_XY_TORQUE,self.MAX_XY_TORQUE,self.MAX_Z_TORQUE])
        self.target_ang_acc_error = np.array([0,0,0])

        self.PWM2RPM_SCALE = 0.2685
        self.PWM2RPM_CONST = 4070.3
        self.MIN_PWM = 20000
        self.MAX_PWM = 65535
        self.HOVER_PWM = (np.sqrt(self.GRAVITY/(4*self.KF)) - self.PWM2RPM_CONST)/self.PWM2RPM_SCALE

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

        # PID parameters
        # self.P_COEFF_ATT_RATE = np.array([0.015, 0.015, 0.02]) 
        # self.I_COEFF_ATT_RATE = np.array([0.02, 0.02, 0.01]) 
        # self.D_COEFF_ATT_RATE = np.array([0.003, 0.0003, 0.0]) 

        # self.P_COEFF_ATT_RATE = np.array([0.00425, 0.00425, 0.002]) 
        # self.I_COEFF_ATT_RATE = np.array([0.01479, 0.01479, 0.01]) 
        # self.D_COEFF_ATT_RATE = np.array([0.0000045, 0.0000045, 0.0]) 

        self.P_COEFF_ATT_RATE       = np.array([250.0, 250.0, 120.0]) 
        self.I_COEFF_ATT_RATE       = np.array([500.0, 500.0, 16.7]) 
        self.D_COEFF_ATT_RATE       = np.array([2.5, 2.5, 0.0]) 
        self.KFF_COEFF_ATT_RATE     = np.array([0.0, 0.0, 0.0])
        self.RATE_INTEGRATION_LIMIT = np.array([33.3, 33.3, 166.7])
        self.OUTPUT_LIMIT           = (2.0)**15 - 1.0
        self.MAX_THRUST_RATIO = 0.9;
        self.MIN_THRUST_RATIO = 0.1;
        self.FIXED_YAW = 0.0;
        self.reset()

    ################################################################################

    def reset(self):
        """Resets the control classes.

        The previous step's and integral errors for both position and attitude are set to zero.

        """
        super().reset()
        #### Initialized PID control variables #####################
        self.last_rpy_rate = np.zeros(3)
        self.last_rpy_rate_e = np.zeros(3)
        self.integral_rpy_rate_error = np.zeros(3)
    
    

    ################################################################################
    
    def computeControl(self,
                       control_timestep,
                       cur_rpy_rate,
                       target_rpy_rate,
                       thrust
                       ):

        """Computes the PID control action (as RPM) for a single drone.

        This methods sequentially calls `_PIDAttitudeControl()`.
        Parameter `cur_ang_vel` is unused.

        Parameters
        ----------
        control_timestep : float
            The time step at which control is computed.
        target_rpy_rates : ndarray, optional
            (3,1)-shaped array of floats containing the desired roll, pitch, and yaw rates.
        thrust : float
            The target thrust along the drone z-axis.

        Returns
        -------
        ndarray
            (4,1)-shaped array of integers containing the RPMs to apply to each of the 4 motors.

        """
        #pwm_thrust = (math.sqrt(thrust / (4*self.KF)) - self.PWM2RPM_CONST) / self.PWM2RPM_SCALE
        pwm_thrust = self.HOVER_PWM + thrust*18000

        rpy_rate_error = target_rpy_rate - cur_rpy_rate

        #ang_acc_error = self.target_ang_acc_error - (cur_rpy_rate - self.last_rpy_rate)/control_timestep
        ang_acc_error = self.target_ang_acc_error + (rpy_rate_error - self.last_rpy_rate_e)/control_timestep
        ang_acc_error[np.isnan(ang_acc_error)] = 0.0 

        self.integral_rpy_rate_error = self.integral_rpy_rate_error + rpy_rate_error*control_timestep

        self.integral_rpy_rate_error = np.clip(self.integral_rpy_rate_error, -self.RATE_INTEGRATION_LIMIT, self.RATE_INTEGRATION_LIMIT)

        #self.last_rpy_rate = cur_rpy_rate
        self.last_rpy_rate_e = rpy_rate_error

        #### PID rpy ####################################
        pwm_torques =   np.multiply(self.P_COEFF_ATT_RATE, rpy_rate_error) \
                      + np.multiply(self.D_COEFF_ATT_RATE, ang_acc_error) \
                      + np.multiply(self.I_COEFF_ATT_RATE, self.integral_rpy_rate_error) \
                      + np.multiply(self.KFF_COEFF_ATT_RATE, target_rpy_rate)
        
        #pwm = pmw_thrust + np.dot(self.MIXER_MATRIX,pwm_torques)

        #pwm = np.clip(pwm, self.MIN_PWM, self.MAX_PWM)

        # deploy body rate to four rotors
        r = pwm_torques[0]/2.0
        p = pwm_torques[1]/2.0
        y = pwm_torques[2]
        m1 = pwm_thrust - r - p - y
        m2 = pwm_thrust - r + p + y
        m3 = pwm_thrust + r + p - y
        m4 = pwm_thrust + r - p + y
        # cmd = np.array([m1,m2,m3,m4])/ 2**16 * 2 - 1.0
        pwm = np.array([m1,m2,m3,m4])
        pwm = np.clip(pwm, self.MIN_PWM, self.MAX_PWM)

        rpm = self.PWM2RPM_SCALE * pwm + self.PWM2RPM_CONST

        return rpm 
    

    ################################################################################
    # def computeControl(self,
    #                    control_timestep,
    #                    cur_rpy_rate,
    #                    target_rpy_rate,
    #                    ):

    #     """Computes the PID control action (as (as RPMs) for a single drone.

    #     This methods sequentially calls `_PIDAttitudeControl()`.
    #     Parameter `cur_ang_vel` is unused.

    #     Parameters
    #     ----------
    #     control_timestep : float
    #         The time step at which control is computed.
    #     target_rpy : ndarray, optional
    #         (3,1)-shaped array of floats containing the desired orientation as roll, pitch, yaw.
    #     target_rpy_rates : ndarray, optional
    #         (3,1)-shaped array of floats containing the desired roll, pitch, and yaw rates.

    #     Returns
    #     -------
    #     ndarray
    #         (3,1)-shaped array of floats containing the torques

    #     """
    #     self.control_counter += 1

    #     """CF2.x PID attitude control. """
    #     # torques = self._PIDAttitudeRateControl(control_timestep,
    #     #                                        cur_rpy_rates,
    #     #                                        target_rpy_rates,
    #     #                                       )
    #     rpy_rate_e = target_rpy_rate - cur_rpy_rate

    #     ang_acc_e = self.target_ang_acc_e - (cur_rpy_rate - self.last_rpy_rate)/control_timestep

    #     self.last_rpy_rate = cur_rpy_rate

    #     self.integral_rpy_rate_e = self.integral_rpy_rate_e - rpy_rate_e*control_timestep

    #     self.integral_rpy_rate_e = np.clip(self.integral_rpy_rate_e, -0.3, 0.3)

    #     #### PID target torques ####################################
    #     torques = - np.multiply(self.P_COEFF_ATT_RATE, rpy_rate_e) \
    #               + np.multiply(self.D_COEFF_ATT_RATE, ang_acc_e) \
    #               + np.multiply(self.I_COEFF_ATT_RATE, self.integral_rpy_rate_e)
    #     torques = np.clip(torques, -self.MAX_TORQUE, self.MAX_TORQUE)
    #     return torques

################################################################################

    # def _PIDAttitudeRateControl(self,
    #                         control_timestep,
    #                         cur_rpy_rates,
    #                         target_rpy_rates
    #                            ):
    #     """CF2.x PID attitude control.

    #     Parameters
    #     ----------
    #     control_timestep : float
    #         The time step at which control is computed.
    #     thrust : float
    #         The target thrust along the drone z-axis.
    #     cur_quat : ndarray
    #         (4,1)-shaped array of floats containing the current orientation as a quaternion.
    #     target_euler : ndarray
    #         (3,1)-shaped array of floats containing the computed target Euler angles.
    #     target_rpy_rates : ndarray
    #         (3,1)-shaped array of floats containing the desired roll, pitch, and yaw rates.

    #     Returns
    #     -------
    #     ndarray
    #         (4,1)-shaped array of integers containing the RPMs to apply to each of the 4 motors.

    #     """
    #     rpy_rates_e = target_rpy_rates - cur_rpy_rates

    #     ang_acc_e = self.target_ang_acc_e - (cur_rpy_rates - self.last_rpy_rates)/control_timestep

    #     self.last_rpy_rates = cur_rpy_rates

    #     self.integral_rpy_rates_e = self.integral_rpy_rates_e - rpy_rates_e*control_timestep

    #     self.integral_rpy_e = np.clip(self.integral_rpy_e, -0.3, 0.3)

    #     #### PID target torques ####################################
    #     torques = - np.multiply(self.P_COEFF_TOR, rpy_rates_e) \
    #                      + np.multiply(self.D_COEFF_TOR, ang_acc_e) \
    #                      + np.multiply(self.I_COEFF_TOR, self.integral_rpy_rates_e)
    #     torques = np.clip(target_torques, -self.MAX_TORQUE, self.MAX_TORQUE)
    #     return torques
    # 