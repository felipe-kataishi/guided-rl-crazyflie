"""
LQRControl.py
This file implements a two-layer LQR controller for the Crazyflie in the
`gym-pybullet-drones` environment.

Classes:
 - LQRNestedControl: wrapper BaseControl that runs outer LQR -> inner LQR -> motor RPM

"""

import numpy as np
from scipy.linalg import solve_continuous_are
from scipy.optimize import nnls
from gym_pybullet_drones.control.BaseControl import BaseControl
from gym_pybullet_drones.utils.enums import DroneModel

class LQRControl(BaseControl):
    """Nested LQR controller combining PositionLQR (outer) and AttitudeLQR (inner).

    Produces motor RPMs in the same way as DSLPIDControl:
    1) PositionLQR -> desired accelerations -> desired roll/pitch/thrust
    2) AttitudeLQR -> torques
    3) Map [thrust, tau_x, tau_y, tau_z] to motor squared RPMs via env.INV_A / env.B_COEFF
    4) NNLS fallback and sqrt -> motor RPMs
    """

    def __init__(self, env,
                 Q_pos=None, R_pos=None,
                 Q_att=None, R_att=None):
        drone_model = DroneModel.CF2X
        super().__init__(drone_model=drone_model)
        self.environment = env
        self.m  = self.environment.M
        self.g  = 9.8
        self.Jx = self.environment.J[0,0]
        self.Jy = self.environment.J[1,1]
        self.Jz = self.environment.J[2,2]

        self.hover_force = self.m*self.g
        self.max_force_from_hover=self.m*4
        self.max_torque_x=self.Jx*600
        self.max_torque_y=self.Jy*600
        self.max_torque_z=self.Jz*200

        self.lower_bounds = np.array([self.hover_force - self.max_force_from_hover,
                                      -self.max_torque_x,
                                      -self.max_torque_y,
                                      -self.max_torque_z])

        self.upper_bounds = np.array([self.hover_force + self.max_force_from_hover,
                                      self.max_torque_x,
                                      self.max_torque_y,
                                      self.max_torque_z])

        self.INV_A = np.array(self.environment.INV_A)
        self.A = np.array(self.environment.A)
        self.B_COEFF = np.array(self.environment.B_COEFF)

        ## Linearization
        # Position : Double-integrator: x_dot = vx; vx_dot = ax
        #States: x_pos = [x, y, z, vx, vy, vz]
        #Inputs: u_pos = [ax, ay, az] (desired accelerations in inertial frame)
        A_pos = np.zeros((6, 6))
        A_pos[0,3],A_pos[1,4],A_pos[2,5] = 1.0, 1.0, 1.0
        B_pos = np.zeros((6, 3))
        B_pos[3, 0],B_pos[4, 1],B_pos[5, 2] = 1.0, 1.0, 1.0

        Q_pos = 1000000 * 1.5 * np.diag([25, 25, 4, 0.25, 0.25, 0.5])#10*1.5*np.diag([25, 25, 4, 0.25, 0.25, 0.5])
        R_pos = 100 * 1500 * np.diag([0.25, 0.25, 0.04])#0.01*1500*np.diag([0.25, 0.25, 0.04])

        P_pos = solve_continuous_are(A_pos, B_pos, Q_pos, R_pos)
        self.K_pos = np.linalg.inv(R_pos) @ B_pos.T @ P_pos

        # Attitude : small-angle attitude stabilization.
        #States: x_att = [phi, theta, psi, p, q, r].
        #Inputs: u_att = [tau_x, tau_y, tau_z].
        A_att = np.zeros((6, 6))
        # phi_dot = p, theta_dot = q, psi_dot = r
        A_att[0,3],A_att[1,4],A_att[2,5] = 1.0, 1.0, 1.0
        # rest zeros (linearized, no coupling)
        B_att = np.zeros((6, 3))
        B_att[3, 0],B_att[4, 1],B_att[5, 2] = 1.0 / self.Jx, 1.0 / self.Jy, 1.0 / self.Jz

        Q_att = 100 * 5 * np.diag([8, 8, 0.4, 0.0625, 0.0625, 0.082])#100*5*np.diag([8, 8, 0.4, 0.0625, 0.0625, 0.082])
        R_att = 0.01 * 100 * np.diag([1 / ((self.Jx * 6.40) ** 2),
                                          1 / ((self.Jy * 6.40) ** 2),
                                          1 / ((self.Jz * 2.00) ** 2)])#0.01*100*np.diag([1/((self.Jx*6.40)**2), 1/((self.Jy*6.40)**2),  1/((self.Jz*2.00)**2)])

        P_att = solve_continuous_are(A_att, B_att, Q_att, R_att)
        self.K_att = np.linalg.inv(R_att) @ B_att.T @ P_att


    def computeControlFromState(self, control_timestep, state, target):
        # Defensive state extraction (adapt indices if your state vector differs)
        pos = state[0:3].copy()
        vel = state[10:13].copy()
        rpy = state[7:10].copy()
        ang_vel = state[13:16].copy()

        # target / references
        pos_ref = np.asarray(target.get("pos", pos))
        vel_ref = np.asarray(target.get("vel", vel))
        # we support optional yaw reference
        yaw_ref = target.get("yaw", None)
        if yaw_ref is None:
            # keep current yaw as reference if none provided
            yaw_ref = rpy[2]
        # desired rpy ref will be provided by outer loop (roll, pitch), yaw by target

        # Outer loop: translational LQR -> desired accelerations
        u_acc = self.PositionLQR(pos, vel, pos_ref, vel_ref)
        # Convert accelerations into desired thrust and desired Euler angles
        # thrust (N)
        thrust = self.m * (self.g + u_acc[2])
        # small-angle approximation to convert lateral accelerations to roll/pitch
        # On many platforms, desired_roll = -ay/g ; desired_pitch = ax/g
        desired_roll  =   np.clip(-u_acc[1] / self.g, - np.pi/3, np.pi/3)
        desired_pitch =   np.clip(u_acc[0]/self.g, - np.pi/3, np.pi/3)
        desired_yaw = yaw_ref

        # Compose the attitude setpoint
        rpy_ref = np.array([desired_roll, desired_pitch, desired_yaw])

        # Inner loop: attitude LQR -> desired torques
        # Note: we set desired angular rates to zero except for yaw-rate if provided in target
        ang_vel_ref = target.get("ang_vel", np.zeros(3))
        tau = self.AttitudeLQR(rpy, ang_vel, rpy_ref, ang_vel_ref)
        tau[0] = - tau[0] # Inverse tau_x
        # Build full control vector: [T, tau_x, tau_y, tau_z]
        u = np.concatenate([[thrust], tau])

        # Clip to actuator capability
        u = np.clip(u, self.lower_bounds, self.upper_bounds)

        # Map to actuator B vector using coefficients and inverse actuator mapping -> squared rpms
        B_vec = np.multiply(u, self.B_COEFF)

        # Solve for squared rpm using linear inverse mapping; fall back to NNLS if negative
        sq_rpm = np.dot(self.INV_A, B_vec)
        if np.min(sq_rpm) < 0:
            sol, res = nnls(self.A, B_vec, maxiter=3 * self.A.shape[1])
            sq_rpm = sol

        motor_rpms = np.sqrt(np.maximum(0.0, sq_rpm))

        return motor_rpms

    def PositionLQR(self,pos, vel, pos_ref, vel_ref=None):
        if vel_ref is None:
            vel_ref = np.zeros(3)
        x = np.concatenate([pos, vel])
        x_ref = np.concatenate([pos_ref, vel_ref])
        err = x - x_ref
        u_acc = - self.K_pos @ err
        return u_acc

    def AttitudeLQR(self, rpy, ang_vel, rpy_ref, ang_vel_ref=None):
        if ang_vel_ref is None:
            ang_vel_ref = np.zeros(3)
        x = np.concatenate([rpy, ang_vel])
        x_ref = np.concatenate([rpy_ref, ang_vel_ref])
        err = x - x_ref
        tau = - self.K_att @ err
        return tau

