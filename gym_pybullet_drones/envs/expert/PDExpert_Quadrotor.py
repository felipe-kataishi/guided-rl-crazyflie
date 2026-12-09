import numpy as np
import torch as th

class PDExpert_Quadrotor:

    def __init__(self,
                 env):

        #self.env = env
        self.g = env.g
        self.m = env.m
        self.Jx = env.Jx
        self.Jy = env.Jy
        self.Jz = env.Jz

        self.max_diff_X = env.max_diff_X
        self.max_diff_Y = env.max_diff_Y
        self.max_diff_Z = env.max_diff_Z
        self.max_angle = env.max_angle
        self.max_yaw_angle = env.max_yaw_angle
        self.max_speed     = env.max_speed
        self.max_ang_speed = env.max_ang_speed


        self.dt_control = env.dt_control


        # The gain values for this PID was obtained using the Matlab simulator and PID Tuning (refer to "quad_sim_simple_euler_I3S.m")

        PID_choice = 0 # Choose 1 for the "Well-tuned" PID other 0 for "Poorly tuned" PID
        
        # "Well-tuned" PID

        if(PID_choice):
            self.Kp_x, self.Kd_x = 73.4,33.4
            self.Kp_y, self.Kd_y = 73.4,33.4
            self.Kp_z, self.Kd_z = 1.7, 0.517

            self.Kp_phi, self.Kd_phi = 0.0967/env.aggr_steps, 0.0088/env.aggr_steps
            self.Kp_theta, self.Kd_theta = 0.0967/env.aggr_steps, 0.0088/env.aggr_steps
            self.Kp_psi, self.Kd_psi = 0.337/env.aggr_steps, 0.0204/env.aggr_steps

        # "Poorly tuned" PID
        else:
            self.Kp_x, self.Kd_x = 2.2377 , 0.8479
            self.Kp_y, self.Kd_y = 2.2377 , 0.8479
            self.Kp_z, self.Kd_z = 0.0931 , 0.0176

            self.Kp_phi, self.Kd_phi = 0.0459/env.aggr_steps, 0.0021/env.aggr_steps
            self.Kp_theta, self.Kd_theta = 0.0459/env.aggr_steps, 0.0021/env.aggr_steps
            self.Kp_psi, self.Kd_psi = 0.0810/env.aggr_steps, 0.0037/env.aggr_steps

        self.alpha = 0.9 # First order filter (low-pass filter) for the derivative component (PID)

        
        self.last_e_x, self.last_e_y, self.last_e_z = env.goal_state[0] - env.state[0], env.goal_state[1] - env.state[1], env.goal_state[2] - env.state[2]

        self.last_e_phi, self.last_e_theta, self.last_e_psi = 0, 0, 0 
        self.last_e_vx, self.last_e_vy, self.last_e_vz = 0, 0, 0
        self.last_e_phi_dot, self.last_e_theta_dot, self.last_e_psi_dot = 0, 0, 0

        
        self.hover_force = self.m*self.g
        self.max_force_from_hover=self.m*2

        self.max_torque_x=self.Jx*640  #Max torque x : 9.0E-3 N.m 
        self.max_torque_y=self.Jy*640  #Max torque y : 9.0E-3 N.m 
        self.max_torque_z=self.Jz*80 #Max torque z : 1.8E-3 N.m 

        self.max_acc_x= 4 # m/s^2
        self.max_acc_y= 4 # m/s^2

         ## Goal state from env

        self.goal_state=env.goal_state

    def get_action(self,
                   obs):

        #Using PD position
        #x, y, z, phi, theta, psi, x_dot, y_dot, z_dot, phi_dot, theta_dot, psi_dot = state

        if type(obs) == th.Tensor:

            shape_ = obs.shape[0]
            observation = obs.cpu().numpy()

            if shape_ > 1:
                self.last_e_phi_replay = np.zeros(shape_)
                self.last_e_phi_dot_replay = np.zeros(shape_)

                self.last_e_theta_replay = np.zeros(shape_)
                self.last_e_theta_dot_replay = np.zeros(shape_)

                self.last_e_psi_replay = np.zeros(shape_)
                self.last_e_psi_dot_replay = np.zeros(shape_)

                self.last_e_x_replay = np.zeros(shape_)
                self.last_e_vx_replay = np.zeros(shape_)

                self.last_e_y_replay = np.zeros(shape_)
                self.last_e_vy_replay = np.zeros(shape_)

                self.last_e_z_replay = np.zeros(shape_)
                self.last_e_vz_replay = np.zeros(shape_)

            
            x, y, z, phi, theta, psi, x_dot, y_dot, z_dot, phi_dot, theta_dot, psi_dot = (self.goal_state[0] - observation[:,0]*self.max_diff_X, self.goal_state[1] - observation[:,1]*self.max_diff_Y, self.goal_state[2] - observation[:,2]*self.max_diff_Z,
                                                                                          observation[:,3]*self.max_angle, observation[:,4]*self.max_angle, observation[:,5]*self.max_yaw_angle,
                                                                                          observation[:,6]*self.max_speed, observation[:,7]*self.max_speed, observation[:,8]*self.max_speed,
                                                                                          observation[:,9]*self.max_ang_speed, observation[:,10]*self.max_ang_speed, observation[:,11]*self.max_ang_speed)
        else:
            observation = obs
            shape_ = 1
            x, y, z, phi, theta, psi, x_dot, y_dot, z_dot, phi_dot, theta_dot, psi_dot = (self.goal_state[0] - observation[0]*self.max_diff_X, self.goal_state[1] - observation[1]*self.max_diff_Y, self.goal_state[2] - observation[2]*self.max_diff_Z,
                                                                                          observation[3]*self.max_angle, observation[4]*self.max_angle, observation[5]*self.max_yaw_angle,
                                                                                          observation[6]*self.max_speed, observation[7]*self.max_speed, observation[8]*self.max_speed,                                                                      observation[9]*self.max_ang_speed, observation[10]*self.max_ang_speed, observation[11]*self.max_ang_speed)

        if (shape_ == 1): #Case not replay

            #### Z position control ########
            e_z = self.goal_state[2] - z
            #e_vz = 0 - z_dot
            e_vz = (e_z - self.last_e_z)/self.dt_control
            e_vz = self.alpha*e_vz + (1-self.alpha)*self.last_e_vz

            #e_int_z =  e_int_z + e_z*self.dt

            Tz = (self.Kp_z*e_z + self.Kd_z*e_vz) + self.hover_force

            Tz = np.clip(Tz,self.hover_force - self.max_force_from_hover, self.hover_force + self.max_force_from_hover)

            #### X position control ########

            e_x = self.goal_state[0] - x
            #e_vx = 0 - x_dot
            e_vx = (e_x - self.last_e_x)/self.dt_control
            e_vx = self.alpha*e_vx + (1-self.alpha)*self.last_e_vx

            acc_x = self.Kp_x*e_x + self.Kd_x*e_vx
            acc_x = np.clip(acc_x,-self.max_acc_x,self.max_acc_x)

            #### Y position control ########

            e_y = self.goal_state[1] - y
            #e_vy = 0 - y_dot
            e_vy = (e_y - self.last_e_y)/self.dt_control
            e_vy = self.alpha*e_vy + (1-self.alpha)*self.last_e_vy

            acc_y = self.Kp_y*e_y + self.Kd_y*e_vy
            acc_y = np.clip(acc_y,-self.max_acc_y,self.max_acc_y)

            #### Phi and Theta angle control ########

            phi_c = self.m*(-acc_x*np.sin(psi)+acc_y*np.cos(psi))/Tz;
            theta_c = self.m*(-acc_x*np.cos(psi)-acc_y*np.sin(psi))/Tz;

            # phi_c = self.m*(acc_y)/Tz
            # theta_c = -self.m*(acc_x)/Tz

            phi_c = np.clip(phi_c,-np.pi/6,np.pi/6)
            theta_c = np.clip(theta_c,-np.pi/6,np.pi/6)

            e_phi = phi_c - phi
            #e_phi_dot = 0 - phi_dot
            e_phi_dot = (e_phi-self.last_e_phi)/self.dt_control
            e_phi_dot = self.alpha*e_phi_dot + (1-self.alpha)*self.last_e_phi_dot

            torque_x = self.Kp_phi*e_phi + self.Kd_phi*e_phi_dot
            torque_x = np.clip(torque_x,-self.max_torque_x,self.max_torque_x)

            e_theta = theta_c - theta
            #e_theta_dot = 0 - theta_dot
            e_theta_dot = (e_theta-self.last_e_theta)/self.dt_control
            e_theta_dot = self.alpha*e_theta_dot + (1-self.alpha)*self.last_e_theta_dot

            torque_y = self.Kp_theta*e_theta + self.Kd_theta*e_theta_dot
            torque_y = np.clip(torque_y,-self.max_torque_y,self.max_torque_y)
            
            #### Psi angle control ########

            e_psi = 0 - psi
            #e_psi_dot = 0 - psi_dot
            e_psi_dot = (e_psi-self.last_e_psi)/self.dt_control
            e_psi_dot = self.alpha*e_psi_dot + (1-self.alpha)*self.last_e_psi_dot

            torque_z = self.Kp_psi*e_psi + self.Kd_psi*e_psi_dot
            torque_z = np.clip(torque_z,-self.max_torque_z,self.max_torque_z)

            self.last_e_z = e_z
            self.last_e_vz = e_vz

            self.last_e_x = e_x
            self.last_e_vx = e_vx

            self.last_e_y = e_y
            self.last_e_vy = e_vy
                    
            self.last_e_phi = e_phi
            self.last_e_phi_dot = e_phi_dot

            self.last_e_theta = e_theta
            self.last_e_theta_dot = e_theta_dot

            self.last_e_psi = e_psi
            self.last_e_psi_dot = e_psi_dot

            #PD_actions = np.array([Tz, torque_x, torque_y, torque_z], dtype=float) #Unnormalized

            PD_actions = np.array([(Tz - self.hover_force)/self.max_force_from_hover, torque_x/self.max_torque_x, torque_y/self.max_torque_y, torque_z/self.max_torque_z], dtype=float) #Normalized
            
        else:

            #### Z position control ########

            e_z = self.goal_state[2] - z
            #e_vz = 0 - z_dot
            e_vz = (e_z - self.last_e_z_replay)/self.dt_control
            e_vz = self.alpha*e_vz + (1-self.alpha)*self.last_e_vz_replay

            #e_int_z =  e_int_z + e_z*self.dt

            Tz = (self.Kp_z*e_z + self.Kd_z*e_vz) + self.hover_force

            Tz = np.clip(Tz,self.hover_force - self.max_force_from_hover, self.hover_force + self.max_force_from_hover)

            #### X position control ########

            e_x = self.goal_state[0] - x
            #e_vx = 0 - x_dot
            e_vx = (e_x - self.last_e_x_replay)/self.dt_control
            e_vx = self.alpha*e_vx + (1-self.alpha)*self.last_e_vx_replay


            acc_x = self.Kp_x*e_x + self.Kd_x*e_vx
            acc_x = np.clip(acc_x,-self.max_acc_x,self.max_acc_x)

            #### Y position control ########

            e_y = self.goal_state[1] - y
            #e_vy = 0 - y_dot
            e_vy = (e_y - self.last_e_y_replay)/self.dt_control
            e_vy = self.alpha*e_vy + (1-self.alpha)*self.last_e_vy_replay

            acc_y = self.Kp_y*e_y + self.Kd_y*e_vy
            acc_y = np.clip(acc_y,-self.max_acc_y,self.max_acc_y)

            #### Phi and Theta angle control ########

            phi_c = self.m*(-acc_x*np.sin(psi)+acc_y*np.cos(psi))/Tz;
            theta_c = self.m*(-acc_x*np.cos(psi)-acc_y*np.sin(psi))/Tz;

            # phi_c = self.m*(acc_y)/Tz
            # theta_c = -self.m*(acc_x)/Tz

            phi_c = np.clip(phi_c,-np.pi/6,np.pi/6)
            theta_c = np.clip(theta_c,-np.pi/6,np.pi/6)

            e_phi = phi_c - phi
            #e_phi_dot = 0 - phi_dot
            e_phi_dot = (e_phi-self.last_e_phi_replay)/self.dt_control
            e_phi_dot = self.alpha*e_phi_dot + (1-self.alpha)*self.last_e_phi_dot_replay

            torque_x = self.Kp_phi*e_phi + self.Kd_phi*e_phi_dot
            torque_x = np.clip(torque_x,-self.max_torque_x,self.max_torque_x)

            e_theta = theta_c - theta
            #e_theta_dot = 0 - theta_dot
            e_theta_dot = (e_theta-self.last_e_theta_replay)/self.dt_control
            e_theta_dot = self.alpha*e_theta_dot + (1-self.alpha)*self.last_e_theta_dot_replay

            torque_y = self.Kp_theta*e_theta + self.Kd_theta*e_theta_dot
            torque_y = np.clip(torque_y,-self.max_torque_y,self.max_torque_y)

            #### Psi angle control ########

            e_psi = 0 - psi
            #e_psi_dot = 0 - psi_dot
            e_psi_dot = (e_psi-self.last_e_psi_replay)/self.dt_control
            e_psi_dot = self.alpha*e_psi_dot + (1-self.alpha)*self.last_e_psi_dot_replay

            torque_z = self.Kp_psi*e_psi + self.Kd_psi*e_psi_dot
            torque_z = np.clip(torque_z,-self.max_torque_z,self.max_torque_z)

            self.last_e_z_replay = e_z
            self.last_e_vz_replay = e_vz

            self.last_e_x_replay = e_x
            self.last_e_vx_replay = e_vx
            
            self.last_e_y_replay = e_y
            self.last_e_vy_replay = e_vy            
            
            self.last_e_phi_replay = e_phi
            self.last_e_phi_dot_replay = e_phi_dot

            self.last_e_theta_replay = e_theta
            self.last_e_theta_dot_replay = e_theta_dot

            self.last_e_psi_replay = e_psi
            self.last_e_psi_dot_replay = e_psi_dot

            #PD_actions = np.array([Tz, torque_x, torque_y, torque_z], dtype=float) #Unnormalized

            PD_actions = np.array([(Tz - self.hover_force)/self.max_force_from_hover, torque_x/self.max_torque_x, torque_y/self.max_torque_y, torque_z/self.max_torque_z], dtype=float) #Normalized

        if type(obs) == th.Tensor:
            PD_actions = th.tensor(PD_actions,dtype=th.float32,device='cuda').reshape(shape_, 4)

        return PD_actions