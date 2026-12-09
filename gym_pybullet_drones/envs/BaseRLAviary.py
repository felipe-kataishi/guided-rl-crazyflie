import os
import numpy as np
import pybullet as p
from gymnasium import spaces
from collections import deque
from scipy.optimize import nnls

from gym_pybullet_drones.envs.BaseAviary import BaseAviary
from gym_pybullet_drones.utils.enums import DroneModel, Physics, ActionType, ObservationType, ImageType
from gym_pybullet_drones.control.DSLPIDControl import DSLPIDControl
from gym_pybullet_drones.envs.expert.AttitudeRatePIDControl import AttitudeRatePIDControl



class BaseRLAviary(BaseAviary):
    """Base single and multi-agent environment class for reinforcement learning."""
    
    ################################################################################

    def __init__(self,
                 drone_model: DroneModel=DroneModel.CF2X,
                 num_drones: int=1,
                 neighbourhood_radius: float=np.inf,
                 initial_xyzs=None,
                 initial_rpys=None,
                 physics: Physics=Physics.PYB,
                 pyb_freq: int = 240,
                 ctrl_freq: int = 240,
                 gui=False,
                 record=False,
                 obs: ObservationType=ObservationType.KIN,
                 act: ActionType=ActionType.RPM,
                 output_folder = 'results',
                 training=True
                 ):
        """Initialization of a generic single and multi-agent RL environment.

        Attributes `vision_attributes` and `dynamics_attributes` are selected
        based on the choice of `obs` and `act`; `obstacles` is set to True 
        and overridden with landmarks for vision applications; 
        `user_debug_gui` is set to False for performance.

        Parameters
        ----------
        drone_model : DroneModel, optional
            The desired drone type (detailed in an .urdf file in folder `assets`).
        num_drones : int, optional
            The desired number of drones in the aviary.
        neighbourhood_radius : float, optional
            Radius used to compute the drones' adjacency matrix, in meters.
        initial_xyzs: ndarray | None, optional
            (NUM_DRONES, 3)-shaped array containing the initial XYZ position of the drones.
        initial_rpys: ndarray | None, optional
            (NUM_DRONES, 3)-shaped array containing the initial orientations of the drones (in radians).
        physics : Physics, optional
            The desired implementation of PyBullet physics/custom dynamics.
        pyb_freq : int, optional
            The frequency at which PyBullet steps (a multiple of ctrl_freq).
        ctrl_freq : int, optional
            The frequency at which the environment steps.
        gui : bool, optional
            Whether to use PyBullet's GUI.
        record : bool, optional
            Whether to save a video of the simulation.
        obs : ObservationType, optional
            The type of observation space (kinematic information or vision)
        act : ActionType, optional
            The type of action space (1 or 3D; RPMS, thurst and torques, waypoint or velocity with PID control; etc.)

        """
        #### Create a buffer for the last .5 sec of actions ########
        self.ACTION_BUFFER_SIZE = 0*int(ctrl_freq//2)
        self.action_buffer = deque(maxlen=self.ACTION_BUFFER_SIZE)

        #### Create a buffer for the last "n" timesteps of states ########
        self.STATES_BUFFER_SIZE =  2 #LAST_TIMESTEPS
        self.states_buffer = deque(maxlen=self.STATES_BUFFER_SIZE)

        self.PAST_ERROR_STATES_SIZE = 3 # err_pos_x, err_pos_y, err_pos_z

        #### Create a buffer for the next "N" timesteps of position ########
        self.ERROR_POS_BUFFER_SIZE = 10 # N
        self.error_pos_buffer = deque(maxlen=self.ERROR_POS_BUFFER_SIZE)

        self.ERROR_POS_SIZE = 3 # err_pos_x, err_pos_y, err_pos_z
        
        #### Create an observation state for the sum of integral error ########
        self.SUM_INTEGRAL_ERROR_SIZE =  0 # sum_int_err_pos_x, sum_int_err_pos_y, sum_int_err_pos_z

        #### Create an observation state target postion and target velocity ########
        self.TARGET_POS_VEL_SIZE =  6 # target_pos_x, target_pos_y, target_pos_z, target_vel_x, target_vel_y, target_vel_z

        ## Maximum angular rates - For use with Action.Type = "CTBR"
        ## Check this values
        # self.MAX_ANG_RATE_XY = 500/180*np.pi
        # self.MAX_ANG_RATE_Z = 500/180*np.pi
        self.MAX_ANG_RATE_XY = np.pi/3
        self.MAX_ANG_RATE_Z = np.pi/3
        ####
        vision_attributes = True if obs == ObservationType.RGB else False

        self.OBS_TYPE = obs
        self.ACT_TYPE = act
        #### Create integrated controllers #########################
        if act in [ActionType.PID, ActionType.VEL, ActionType.ONE_D_PID]:
            os.environ['KMP_DUPLICATE_LIB_OK']='True'
            if drone_model in [DroneModel.CF2X, DroneModel.CF2P]:
                self.ctrl = [DSLPIDControl(drone_model=DroneModel.CF2X) for i in range(num_drones)]
            else:
                print("[ERROR] in BaseRLAviary.__init()__, no controller is available for the specified drone_model")

        if act in [ActionType.CTBR]:
            os.environ['KMP_DUPLICATE_LIB_OK']='True'
            if drone_model in [DroneModel.CF2X, DroneModel.CF2P]:
                self.ctrl = [AttitudeRatePIDControl(drone_model=DroneModel.CF2X) for i in range(num_drones)]
            else:
                print("[ERROR] in BaseRLAviary.__init()__, no controller is available for the specified drone_model")                

        super().__init__(drone_model=drone_model,
                         num_drones=num_drones,
                         neighbourhood_radius=neighbourhood_radius,
                         initial_xyzs=initial_xyzs,
                         initial_rpys=initial_rpys,
                         physics=physics,
                         pyb_freq=pyb_freq,
                         ctrl_freq=ctrl_freq,
                         gui=gui,
                         record=record, 
                         obstacles=True, # Add obstacles for RGB observations and/or FlyThruGate
                         user_debug_gui=False, # Remove of RPM sliders from all single agent learning aviaries
                         vision_attributes=vision_attributes,
                         output_folder=output_folder,
                         training=training
                         )

        #### Initiliaze the sum of integral error state
        
        self.sum_integral_error = np.zeros((self.NUM_DRONES,self.SUM_INTEGRAL_ERROR_SIZE))
        self.STEPS_TO_TARGET = int(0.5/self.CTRL_TIMESTEP) #Number of steps to reach the target ? 2 seconds in timesteps (Not precise value)

        #### Set a limit on the maximum target speed ###############
        if act == ActionType.VEL:
            self.SPEED_LIMIT = 0.03 * self.MAX_SPEED_KMH * (1000/3600)

    ################################################################################

    def _addObstacles(self):
        """Add obstacles to the environment.

        Only if the observation is of type RGB, 4 landmarks are added.
        Overrides BaseAviary's method.

        """
        if self.OBS_TYPE == ObservationType.RGB:
            p.loadURDF("block.urdf",
                       [1, 0, .1],
                       p.getQuaternionFromEuler([0, 0, 0]),
                       physicsClientId=self.CLIENT
                       )
            p.loadURDF("cube_small.urdf",
                       [0, 1, .1],
                       p.getQuaternionFromEuler([0, 0, 0]),
                       physicsClientId=self.CLIENT
                       )
            p.loadURDF("duck_vhacd.urdf",
                       [-1, 0, .1],
                       p.getQuaternionFromEuler([0, 0, 0]),
                       physicsClientId=self.CLIENT
                       )
            p.loadURDF("teddy_vhacd.urdf",
                       [0, -1, .1],
                       p.getQuaternionFromEuler([0, 0, 0]),
                       physicsClientId=self.CLIENT
                       )
        else:
            pass

    ################################################################################

    def _actionSpace(self):
        """Returns the action space of the environment.

        Returns
        -------
        spaces.Box
            A Box of size NUM_DRONES x 4, 3, or 1, depending on the action type.

        """
        if self.ACT_TYPE in [ActionType.RPM, ActionType.VEL,ActionType.DYN,ActionType.SRT,ActionType.CTBR]:
            size = 4      
        elif self.ACT_TYPE==ActionType.PID:
            size = 3
        elif self.ACT_TYPE in [ActionType.ONE_D_RPM, ActionType.ONE_D_PID]:
            size = 1
        else:
            print("[ERROR] in BaseRLAviary._actionSpace()")
            exit()
        act_lower_bound = np.array([-1*np.ones(size) for i in range(self.NUM_DRONES)])
        act_upper_bound = np.array([+1*np.ones(size) for i in range(self.NUM_DRONES)])
        #
        for i in range(self.ACTION_BUFFER_SIZE):
            self.action_buffer.append(np.zeros((self.NUM_DRONES,size)))
        #
        return spaces.Box(low=act_lower_bound, high=act_upper_bound, dtype=np.float32)

    ################################################################################

    def _preprocessAction(self,
                          action
                          ):
        """Pre-processes the action passed to `.step()` into motors' RPMs.

        Parameter `action` is processed differenly for each of the different
        action types: the input to n-th drone, `action[n]` can be of length
        1, 3, or 4, and represent RPMs, desired thrust and torques, or the next
        target position to reach using PID control.

        Parameter `action` is processed differenly for each of the different
        action types: `action` can be of length 1, 3, or 4 and represent 
        RPMs, desired thrust and torques, the next target position to reach 
        using PID control, a desired velocity vector, etc.

        Parameters
        ----------
        action : ndarray
            The input action for each drone, to be translated into RPMs.

        Returns
        -------
        ndarray
            (NUM_DRONES, 4)-shaped array of ints containing to clipped RPMs
            commanded to the 4 motors of each drone.

        """
        ## Add new action to the action buffer
        self.action_buffer.append(action)

        rpm = np.zeros((self.NUM_DRONES,4))
        
        for k in range(action.shape[0]):
            target  = action[k, :]
            actions = action[k, :]
            if self.ACT_TYPE == ActionType.RPM:
                rpm[k,:] = np.array(self.HOVER_RPM * (1+0.05*target))
            elif self.ACT_TYPE == ActionType.PID:
                state = self._getDroneStateVector(k)
                next_pos = self._calculateNextStep(
                    current_position=state[0:3],
                    destination=target,
                    step_size=1,
                    )
                rpm_k, _, _ = self.ctrl[k].computeControl(control_timestep=self.CTRL_TIMESTEP,
                                                        cur_pos=state[0:3],
                                                        cur_quat=state[3:7],
                                                        cur_vel=state[10:13],
                                                        cur_ang_vel=state[13:16],
                                                        target_pos=next_pos
                                                        )
                rpm[k,:] = rpm_k
            elif self.ACT_TYPE == ActionType.VEL:
                state = self._getDroneStateVector(k)
                if np.linalg.norm(target[0:3]) != 0:
                    v_unit_vector = target[0:3] / np.linalg.norm(target[0:3])
                else:
                    v_unit_vector = np.zeros(3)
                temp, _, _ = self.ctrl[k].computeControl(control_timestep=self.CTRL_TIMESTEP,
                                                        cur_pos=state[0:3],
                                                        cur_quat=state[3:7],
                                                        cur_vel=state[10:13],
                                                        cur_ang_vel=state[13:16],
                                                        target_pos=state[0:3], # same as the current position
                                                        target_rpy=np.array([0,0,state[9]]), # keep current yaw
                                                        target_vel=self.SPEED_LIMIT * np.abs(target[3]) * v_unit_vector # target the desired velocity vector
                                                        )
                rpm[k,:] = temp
            elif self.ACT_TYPE == ActionType.ONE_D_RPM:
                rpm[k,:] = np.repeat(self.HOVER_RPM * (1+0.05*target), 4)
            elif self.ACT_TYPE == ActionType.ONE_D_PID:
                state = self._getDroneStateVector(k)
                res, _, _ = self.ctrl[k].computeControl(control_timestep=self.CTRL_TIMESTEP,
                                                        cur_pos=state[0:3],
                                                        cur_quat=state[3:7],
                                                        cur_vel=state[10:13],
                                                        cur_ang_vel=state[13:16],
                                                        target_pos=state[0:3]+0.1*np.array([0,0,target[0]])
                                                        )
                rpm[k,:] = res
                
            elif self.ACT_TYPE == ActionType.DYN:

                ## Computing Collective Thrust and Torques - /!\ Attention to the constraints
                thrust     = (actions[0]+1)/2*(self.MAX_THRUST)
                torque_x   = actions[1]*self.MAX_XY_TORQUE
                torque_y   = actions[2]*self.MAX_XY_TORQUE
                torque_z   = actions[3]*self.MAX_Z_TORQUE

                B = np.multiply(np.array([thrust, torque_x, torque_y, torque_z]), self.B_COEFF)
                sq_rpm = np.dot(self.INV_A, B)

                #### NNLS if any of the desired ang vel is negative ########
                if np.min(sq_rpm) < 0:
                    sol, res = nnls(self.A,
                                    B,
                                    maxiter=3*self.A.shape[1]
                                    )
                    sq_rpm = sol
                rpm[k,:] = np.sqrt(sq_rpm)

            elif self.ACT_TYPE == ActionType.SRT:

                ## Computing each motor individual Thrust (Single-Rotor Thrust SRT)
                ## Motors configuration:
                #           x
                #         4 | 1
                #       y --o
                #         3   2
                #

                ## For debugging:
                # if all(np.abs(actions)>1):
                #     print('Error')

                thrust_1   = (actions[0]+1)/2*(self.MAX_THRUST/4)
                thrust_2   = (actions[1]+1)/2*(self.MAX_THRUST/4)
                thrust_3   = (actions[2]+1)/2*(self.MAX_THRUST/4)
                thrust_4   = (actions[3]+1)/2*(self.MAX_THRUST/4)

                #observation = np.array([[self._clipAndNormalizeState(self._getDroneStateVector(k))]])
                # observation = np.array([self._computeObs()]) ## For backstepping
                # expert_action = self.expert.get_action_unnormalized(observation)
                # thrust_1 = expert_action[0]
                # thrust_2 = expert_action[1]
                # thrust_3 = expert_action[2]
                # thrust_4 = expert_action[3]

                if(thrust_1<0 or thrust_2<0 or thrust_3<0 or thrust_4<0):
                    print("Stop here")

                rpm_1 = np.sqrt(thrust_1/self.KF)
                rpm_2 = np.sqrt(thrust_2/self.KF)
                rpm_3 = np.sqrt(thrust_3/self.KF)
                rpm_4 = np.sqrt(thrust_4/self.KF)

                rpm[k,:] = np.array([rpm_1,rpm_2,rpm_3,rpm_4])

                ## For debugging:
                # if all(rpm[k,:]<0) or all(rpm[k,:]!=rpm[k,:]):
                #     print('Error')

                ## V2: Computing Collective Thrust and Torques - /!\ Attention to the constraints
                # thrust   = thrust_1 + thrust_2 + thrust_3 + thrust_4
                # torque_x = self.L/np.sqrt(2)*( thrust_1 + thrust_2 - thrust_3 - thrust_4)
                # torque_y = self.L/np.sqrt(2)*(-thrust_1 + thrust_2 + thrust_3 - thrust_4)
                # torque_z = self.KM/self.KF*(-thrust_1 + thrust_2 - thrust_3 + thrust_4)
                # B = np.multiply(np.array([thrust, torque_x, torque_y, torque_z]), self.B_COEFF)
                # sq_rpm = np.dot(self.INV_A, B)
                # #### NNLS if any of the desired ang vel is negative ########
                # if np.min(sq_rpm) < 0:
                #     sol, res = nnls(self.A,
                #                     B,
                #                     maxiter=3*self.A.shape[1]
                #                     )
                #     sq_rpm = sol
                # rpm[k,:] = np.sqrt(sq_rpm)

            elif self.ACT_TYPE == ActionType.CTBR:
                
                state = self._getDroneStateVector(k)

                ## Computing Collective Thrust and Torques - /!\ Attention to the constraints
                # High-level actions
                #thrust     = (actions[0]+1)/2*(self.MAX_THRUST)
                thrust     = actions[0]
                omega_x_ref   = actions[1]*self.MAX_ANG_RATE_XY
                omega_y_ref   = actions[2]*self.MAX_ANG_RATE_XY
                omega_z_ref   = actions[3]*self.MAX_ANG_RATE_Z

                omega_ref = np.array([omega_x_ref,omega_y_ref,omega_z_ref])

                # Low-level controller:

                # torques = self.ctrl[k].computeControl(control_timestep=self.CTRL_TIMESTEP,
                #                                       cur_rpy_rate=state[13:16],
                #                                       target_rpy_rate=omega_ref,
                #                                      )

                # B = np.multiply(np.array([thrust, torques[0], torques[1], torques[2]]), self.B_COEFF)
                # sq_rpm = np.dot(self.INV_A, B)

                # #### NNLS if any of the desired ang vel is negative ########
                # if np.min(sq_rpm) < 0:
                #     sol, res = nnls(self.A,
                #                     B,
                #                     maxiter=3*self.A.shape[1]
                #                     )
                #     sq_rpm = sol

                # rpm[k,:] = np.sqrt(sq_rpm)

                rpm[k,:] = self.ctrl[k].computeControl(control_timestep=self.CTRL_TIMESTEP,
                                                       cur_rpy_rate=state[13:16],
                                                       target_rpy_rate=omega_ref,
                                                       thrust=thrust
                                                      )

            else:
                print("[ERROR] in BaseRLAviary._preprocessAction()")
                exit()
        return rpm

    ################################################################################

    def _observationSpace(self):
        """Returns the observation space of the environment.

        Returns
        -------
        ndarray
            A Box() of shape (NUM_DRONES,H,W,4) or (NUM_DRONES,12) depending on the observation type.

        """
        if self.OBS_TYPE == ObservationType.RGB:
            return spaces.Box(low=0,
                              high=255,
                              shape=(self.NUM_DRONES, self.IMG_RES[1], self.IMG_RES[0], 4), dtype=np.uint8)
        elif self.OBS_TYPE == ObservationType.KIN:
            ############################################################
            #### OBS SPACE OF SIZE 12
            #### Observation vector ### X        Y        Z       Q1   Q2   Q3   Q4   R       P       Y       VX       VY       VZ       WX       WY       WZ
            lo = -np.inf
            hi = np.inf
            obs_lower_bound = np.array([[lo,lo,0, lo,lo,lo,lo,lo,lo,lo,lo,lo] for i in range(self.NUM_DRONES)])
            obs_upper_bound = np.array([[hi,hi,hi,hi,hi,hi,hi,hi,hi,hi,hi,hi] for i in range(self.NUM_DRONES)])

            #### Add action buffer to observation space ################
            act_lo = -1
            act_hi = +1
            for i in range(self.ACTION_BUFFER_SIZE):
                if self.ACT_TYPE in [ActionType.RPM, ActionType.VEL,ActionType.DYN,ActionType.SRT,ActionType.CTBR]:
                    obs_lower_bound = np.hstack([obs_lower_bound, np.array([[act_lo,act_lo,act_lo,act_lo] for i in range(self.NUM_DRONES)])])
                    obs_upper_bound = np.hstack([obs_upper_bound, np.array([[act_hi,act_hi,act_hi,act_hi] for i in range(self.NUM_DRONES)])])
                elif self.ACT_TYPE==ActionType.PID:
                    obs_lower_bound = np.hstack([obs_lower_bound, np.array([[act_lo,act_lo,act_lo] for i in range(self.NUM_DRONES)])])
                    obs_upper_bound = np.hstack([obs_upper_bound, np.array([[act_hi,act_hi,act_hi] for i in range(self.NUM_DRONES)])])
                elif self.ACT_TYPE in [ActionType.ONE_D_RPM, ActionType.ONE_D_PID]:
                    obs_lower_bound = np.hstack([obs_lower_bound, np.array([[act_lo] for i in range(self.NUM_DRONES)])])
                    obs_upper_bound = np.hstack([obs_upper_bound, np.array([[act_hi] for i in range(self.NUM_DRONES)])])
            return spaces.Box(low=obs_lower_bound, high=obs_upper_bound, dtype=np.float32)


        elif self.OBS_TYPE == ObservationType.KIN_V2:
            ############################################################
            #### OBS SPACE OF SIZE 12 + STATES_BUFFER_SIZE + ACTION_BUFFER_SIZE + SUM_INTEGRAL_ERROR + TARGET_POSITION + TARGET_VELOCITIES
            #### Observation vector ### err_X, err_Y, err_Z, phi, theta, psi, VX, VY, VZ, WX, WY, WZ
            obs_size = 12
            lo = -1
            hi = +1
            obs_lower_bound = np.array([lo*np.ones(obs_size) for i in range(self.NUM_DRONES)])
            obs_upper_bound = np.array([hi*np.ones(obs_size) for i in range(self.NUM_DRONES)])
            
            ## Initialization of past states buffer:

            for i in range(self.STATES_BUFFER_SIZE):
                self.states_buffer.append(np.zeros((self.NUM_DRONES,self.PAST_ERROR_STATES_SIZE)))
            
            #### Add past states buffer to observation space ###########
            ## err_X_1, err_X_2, err_Y_1, err_Y_2, err_Z_1, err_Z_2

            for i in range(self.STATES_BUFFER_SIZE):
                obs_lower_bound = np.hstack([obs_lower_bound, np.array([lo*np.ones(self.PAST_ERROR_STATES_SIZE) for i in range(self.NUM_DRONES)])])
                obs_upper_bound = np.hstack([obs_upper_bound, np.array([hi*np.ones(self.PAST_ERROR_STATES_SIZE) for i in range(self.NUM_DRONES)])])

            #### Add action buffer to observation space ################
            act_lo = -1
            act_hi = +1

            for i in range(self.ACTION_BUFFER_SIZE):
                if self.ACT_TYPE in [ActionType.RPM, ActionType.VEL,ActionType.DYN,ActionType.SRT,ActionType.CTBR]:
                    obs_lower_bound = np.hstack([obs_lower_bound, np.array([[act_lo,act_lo,act_lo,act_lo] for i in range(self.NUM_DRONES)])])
                    obs_upper_bound = np.hstack([obs_upper_bound, np.array([[act_hi,act_hi,act_hi,act_hi] for i in range(self.NUM_DRONES)])])
                elif self.ACT_TYPE==ActionType.PID:
                    obs_lower_bound = np.hstack([obs_lower_bound, np.array([[act_lo,act_lo,act_lo] for i in range(self.NUM_DRONES)])])
                    obs_upper_bound = np.hstack([obs_upper_bound, np.array([[act_hi,act_hi,act_hi] for i in range(self.NUM_DRONES)])])
                elif self.ACT_TYPE in [ActionType.ONE_D_RPM, ActionType.ONE_D_PID]:
                    obs_lower_bound = np.hstack([obs_lower_bound, np.array([[act_lo] for i in range(self.NUM_DRONES)])])
                    obs_upper_bound = np.hstack([obs_upper_bound, np.array([[act_hi] for i in range(self.NUM_DRONES)])])

            #### Add sum of past integral errors ################

            obs_lower_bound = np.hstack([obs_lower_bound, np.array([lo*np.ones(self.SUM_INTEGRAL_ERROR_SIZE) for i in range(self.NUM_DRONES)])])
            obs_upper_bound = np.hstack([obs_upper_bound, np.array([hi*np.ones(self.SUM_INTEGRAL_ERROR_SIZE) for i in range(self.NUM_DRONES)])])

            #### Add target position and target velocities ################

            obs_lower_bound = np.hstack([obs_lower_bound, np.array([lo*np.ones(self.TARGET_POS_VEL_SIZE) for i in range(self.NUM_DRONES)])])
            obs_upper_bound = np.hstack([obs_upper_bound, np.array([hi*np.ones(self.TARGET_POS_VEL_SIZE) for i in range(self.NUM_DRONES)])])

            return spaces.Box(low=obs_lower_bound, high=obs_upper_bound, dtype=np.float32)

            ############################################################
        elif self.OBS_TYPE == ObservationType.KIN_SIMPLE:
            ############################################################
            #### OBS SPACE OF SIZE 3*N + 3 + 9
            #### Observation vector ### err_pos_0, ..., error_pos_N, ..., VX, VY, VZ, Rotation matrix
            obs_size = self.ERROR_POS_SIZE*self.ERROR_POS_BUFFER_SIZE + 3 + 9
            lo = -1
            hi = +1
            obs_lower_bound = np.array([lo*np.ones(obs_size) for i in range(self.NUM_DRONES)])
            obs_upper_bound = np.array([hi*np.ones(obs_size) for i in range(self.NUM_DRONES)])
            
            ## Initialization of next position error buffer:

            for i in range(self.ERROR_POS_BUFFER_SIZE):
                self.error_pos_buffer.append(np.zeros((self.NUM_DRONES,self.ERROR_POS_SIZE)))

            return spaces.Box(low=obs_lower_bound, high=obs_upper_bound, dtype=np.float32)

        else:
            print("[ERROR] in BaseRLAviary._observationSpace()")
    
    ################################################################################

    def _computeObs(self):
        """Returns the current observation of the environment.

        Returns
        -------
        ndarray
            A Box() of shape (NUM_DRONES,H,W,4) or (NUM_DRONES,12) depending on the observation type.

        """
        if self.OBS_TYPE == ObservationType.RGB:
            if self.step_counter%self.IMG_CAPTURE_FREQ == 0:
                for i in range(self.NUM_DRONES):
                    self.rgb[i], self.dep[i], self.seg[i] = self._getDroneImages(i,
                                                                                 segmentation=False
                                                                                 )
                    #### Printing observation to PNG frames example ############
                    if self.RECORD:
                        self._exportImage(img_type=ImageType.RGB,
                                          img_input=self.rgb[i],
                                          path=self.ONBOARD_IMG_PATH+"drone_"+str(i),
                                          frame_num=int(self.step_counter/self.IMG_CAPTURE_FREQ)
                                          )
            return np.array([self.rgb[i] for i in range(self.NUM_DRONES)]).astype('float32')
        elif self.OBS_TYPE == ObservationType.KIN:
            ############################################################
            #### OBS SPACE OF SIZE 12
            num_obs = self.observation_space.shape[1] - self.ACTION_BUFFER_SIZE
            obs_12 = np.zeros((self.NUM_DRONES,num_obs))
            for i in range(self.NUM_DRONES):
                #obs_12[i,] = self._clipAndNormalizeState(self._getDroneStateVector(i))
                obs = self._getDroneStateVector(i)
                obs_12[i, :] = np.hstack([obs[0:3], obs[7:10], obs[10:13], obs[13:16]]).reshape(12,)
            ret = np.array([obs_12[i, :] for i in range(self.NUM_DRONES)]).astype('float32')
            
            #### Add action buffer to observation #######################
            for i in range(self.ACTION_BUFFER_SIZE):
                ret = np.hstack([ret, np.array([self.action_buffer[i][j, :] for j in range(self.NUM_DRONES)])])
            return ret

        elif self.OBS_TYPE == ObservationType.KIN_V2:
            ############################################################
            #### OBS SPACE OF SIZE 12
            num_obs = (self.observation_space.shape[1] 
                     - self.PAST_ERROR_STATES_SIZE*self.STATES_BUFFER_SIZE
                     - self.action_space.shape[1]*self.ACTION_BUFFER_SIZE 
                     - self.SUM_INTEGRAL_ERROR_SIZE
                     - self.TARGET_POS_VEL_SIZE)
            
            ## Getting the observation of size 12 
            ##Position error, angles, velocities, angular velocities
            ## Using the function _clipandNormalizeState

            obs_12 = np.zeros((self.NUM_DRONES,num_obs))
            for i in range(self.NUM_DRONES):
                obs_12[i, :] = self._clipAndNormalizeState(self._getDroneStateVector(i))

            ret = np.array([obs_12[i, :] for i in range(self.NUM_DRONES)]).astype('float32')

            #### Add states buffer to observation #######################

            for i in range(self.STATES_BUFFER_SIZE):
                ret = np.hstack([ret, np.array([self.states_buffer[i][j, :] for j in range(self.NUM_DRONES)])])

            ## Add new observation (past error) to the state buffer
            self.states_buffer.append(ret[:,0:3]) #First 3 elements - shape: (NUM_DRONES,3)

            #### Add action buffer to observation #######################
            for i in range(self.ACTION_BUFFER_SIZE):
                ret = np.hstack([ret, np.array([self.action_buffer[i][j, :] for j in range(self.NUM_DRONES)])])

            #### Add sum of past integral errors state ##################
            # self.SUM_INTEGRAL_ERROR_SIZE =  3 # sum_int_err_pos_x, sum_int_err_pos_y, sum_int_err_pos_z
            #self.sum_integral_error = np.zeros((self.SUM_INTEGRAL_ERROR_SIZE,self.NUM_DRONES))
            
            #self.sum_integral_error = self.sum_integral_error + np.array([(obs_12[i,0:3]*self.MAX_XY) for i in range(self.NUM_DRONES)]).astype('float32')*self.CTRL_TIMESTEP
            #self.sum_integral_error = np.clip(self.sum_integral_error,-self.STEPS_TO_TARGET*self.MAX_XY*self.CTRL_TIMESTEP,self.STEPS_TO_TARGET*self.MAX_XY*self.CTRL_TIMESTEP)
            if(self.SUM_INTEGRAL_ERROR_SIZE>0):
                self.sum_integral_error = self.sum_integral_error + np.array([(obs_12[i,0:3]) for i in range(self.NUM_DRONES)]).astype('float32')*self.CTRL_TIMESTEP
            else:
                self.sum_integral_error = self.sum_integral_error

            self.sum_integral_error = np.clip(self.sum_integral_error,-self.STEPS_TO_TARGET*self.CTRL_TIMESTEP,self.STEPS_TO_TARGET*self.CTRL_TIMESTEP)
            
            self.sum_integral_error_normalized = self.sum_integral_error/(self.STEPS_TO_TARGET*self.CTRL_TIMESTEP)
            
            ret = np.hstack([ret, np.array([self.sum_integral_error_normalized[j, :] for j in range(self.NUM_DRONES)])])
            

            #### Add target_position an velocities  - Normalized and clipped? ##################
            if(self.TARGET_POS_VEL_SIZE>0):
                target_pos = self.TARGET_POSITION[min(self.step_counter,self.TARGET_POSITION.shape[0]-1)]/self.MAX_XY
                target_pos = np.clip(target_pos,-self.MAX_XY,self.MAX_XY)

                target_vel = self.TARGET_VELOCITY[min(self.step_counter,self.TARGET_VELOCITY.shape[0]-1)]/self.MAX_LIN_VEL
                target_vel = np.clip(target_vel,-self.MAX_LIN_VEL,self.MAX_LIN_VEL)

                target_pos_vel = np.hstack([target_pos,target_vel])
                ret = np.hstack([ret, np.array([target_pos_vel for j in range(self.NUM_DRONES)])])
            return ret


        elif self.OBS_TYPE == ObservationType.KIN_SIMPLE:
            ############################################################
            #### STATE SPACE OF SIZE 20
            num_state = 20
            #[self.pos, self.quat, self.rpy,self.vel, self.ang_v, self.last_clipped_action]
            state = np.zeros((self.NUM_DRONES,num_state))
            for i in range(self.NUM_DRONES):
                state[i, :] = self._getDroneStateVector(i)

            rotMatrix = np.array(p.getMatrixFromQuaternion(state[0,3:7])) # Already between [-1,1]
            linVel_Clipped = np.clip(state[0,10:13], -self.MAX_LIN_VEL, self.MAX_LIN_VEL)
            linVel_Norm = linVel_Clipped/ self.MAX_LIN_VEL

            pos_Clipped =  np.clip(state[0,0:3],-self.MAX_XY, self.MAX_XY)

            ## Add new relative error to the state buffer
            if(self.ERROR_POS_BUFFER_SIZE>0):
                for j in range(self.ERROR_POS_BUFFER_SIZE):
                    ctrl_idx = min(self.step_counter,self.TARGET_POSITION.shape[0]-1)
                    idx = np.clip(ctrl_idx+j,0,self.TARGET_POSITION.shape[0]-1)
                    errorPos      =  np.clip(self.TARGET_POSITION[idx,:] - pos_Clipped,-self.MAX_XY, self.MAX_XY)
                    errorPos_Norm =  errorPos/self.MAX_XY
                    self.error_pos_buffer.append(errorPos_Norm)

            errorPos_Vector = np.hstack(self.error_pos_buffer) # Length = 30

            ret = np.array([np.hstack([errorPos_Vector,linVel_Norm,rotMatrix]).astype('float32')])

            return ret

            ############################################################
        else:
            print("[ERROR] in BaseRLAviary._computeObs()")

    def _clipAndNormalizeState(self,
                               state
                               ):
        """Normalizes a drone's state to the [-1,1] range.

        Must be implemented in a subclass.

        Parameters
        ----------
        state : ndarray
            Array containing the non-normalized state of a single drone.

        """
        raise NotImplementedError
