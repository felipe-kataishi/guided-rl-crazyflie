import numpy as np
import math
import matplotlib.pyplot as plt

def TrainTrajectoryGenerator(env):

    ##### Constants #######

    SIM_FREQ = env.PYB_FREQ
    CTRL_FREQ = env.CTRL_FREQ
    EPISODE_LEN_SEC = env.EPISODE_LEN_SEC
    PYB_STEPS_PER_CTRL = env.PYB_STEPS_PER_CTRL

    TIMESTEP = env.PYB_TIMESTEP
    CTRL_TIMESTEP = env.CTRL_TIMESTEP

    MAX_LIN_VEL_XY = env.MAX_LIN_VEL 
    MAX_LIN_VEL_Z = env.MAX_LIN_VEL

    MAX_XY = env.MAX_XY
    MAX_Z = env.MAX_Z

    TRAJ_STEPS = int((SIM_FREQ * EPISODE_LEN_SEC))


    ###### Set of trajectories ######
    ## 0) Hover
    ## 1) Circle (XY); 2) Circle (YZ);  3) Circle (XZ);
    ## 4) Lemniscate/eight-shaped (XY); 5) Lemniscate (YZ); 6) Lemniscate(XZ)
    ## 7) Helical-trajectory
    ## 8) Aggresive trajectory 1
    ## 9) Aggresive trajectory 2
    ## 10) Aggresive trajectory 3
    ## 11) Steps trajectory
    ## 12) Square trajectory
    ## 13) Polinomial - 5th degree
    ## 14 ... ) LSPB/Trapezoidal

    ## Spline-S ? LSPB ?

    NUM_SET_TRAJ = 15

    ###### Trajectory position generator for training ######

    TARGET_POSITION = np.zeros([NUM_SET_TRAJ,TRAJ_STEPS,3])

    ## Adding noise:
    #xn_t = 0.02*np.random.rand(TRAJ_STEPS,4) # x_noise_traj
    #yn_t = 0.02*np.random.rand(TRAJ_STEPS,4) # y_noise_traj
    #zn_t = 0.05*np.random.rand(TRAJ_STEPS,4) # z_noise_traj


    ## 0) Hover
    traj_ones = np.ones(TRAJ_STEPS)
    x_HOVER, y_HOVER, z_HOVER = 0 ,0 , 1

    TARGET_POSITION[0,:,:] = np.array([x_HOVER*traj_ones,
                                       y_HOVER*traj_ones,
                                       z_HOVER*traj_ones]).T

    ## 1) Circle (XY)
    R_CIRCLE = 0.5
    x_CENTRE, y_CENTRE, z_CENTRE = 0.2, 0.2, 0.8

    T_CIRCLE = 2*np.pi/TRAJ_STEPS # Period in function of duration traj - Circle 

    TARGET_POSITION[1, :] = np.array([[R_CIRCLE*np.cos(T_CIRCLE*float(t)) + x_CENTRE,
                                       R_CIRCLE*np.sin(T_CIRCLE*float(t)) + y_CENTRE,
                                       z_CENTRE] for t in range(0,TRAJ_STEPS)])


    ## 2) Circle (YZ)
    TARGET_POSITION[2, :] = np.array([[x_CENTRE,
                                       R_CIRCLE*np.cos(T_CIRCLE*float(t)) + y_CENTRE,
                                       R_CIRCLE*np.sin(T_CIRCLE*float(t)) + z_CENTRE]
                                       for t in range(0,TRAJ_STEPS)])

    ## 3) Circle (XZ)
    TARGET_POSITION[3, :] = np.array([[R_CIRCLE*np.cos(T_CIRCLE*float(t)) + x_CENTRE,
                                       y_CENTRE,
                                       R_CIRCLE*np.sin(T_CIRCLE*float(t)) + z_CENTRE]
                                       for t in range(0,TRAJ_STEPS)])


    ## 4) ### Aggressive figure eight#
    SCALE_EIGHT = 0.5
    T_EIGHT = 2*np.pi/TRAJ_STEPS

    TARGET_POSITION[4, :] = np.array([[SCALE_EIGHT*np.cos(T_EIGHT*float(t)),
                                       SCALE_EIGHT/2*np.sin(2*T_EIGHT*float(t)),
                                       1] for t in range(0,TRAJ_STEPS)])

    ## 5) Lemniscate (YZ)
    TARGET_POSITION[5, :] = np.array([[0,
                                       SCALE_EIGHT*np.cos(T_EIGHT*float(t)),
                                       1 + SCALE_EIGHT/2*np.sin(2*T_EIGHT*float(t))]
                                       for t in range(0,TRAJ_STEPS)])


    ## 6) Lemniscate(XZ)
    TARGET_POSITION[6, :] = np.array([[SCALE_EIGHT*np.cos(T_EIGHT*float(t)),
                                       0,
                                       1 + SCALE_EIGHT/2*np.sin(2*T_EIGHT*float(t))]
                                       for t in range(0,TRAJ_STEPS)])

    ## 7) Helical-trajectory
    Z_RATE = 0.3
    TARGET_POSITION[7, :] = np.array([[R_CIRCLE*np.cos(T_CIRCLE*float(t)) + x_CENTRE,
                                       R_CIRCLE*np.sin(T_CIRCLE*float(t)) + y_CENTRE,
                                       Z_RATE*float(t)/TRAJ_STEPS + z_CENTRE] for t in range(0,TRAJ_STEPS)])


    ## 8) Aggresive trajectory 2 (Circle (XY) faster) 
    TARGET_POSITION[8, :] = np.array([[R_CIRCLE*np.cos(2.5*T_CIRCLE*float(t)) + x_CENTRE,
                                       R_CIRCLE*np.sin(2.5*T_CIRCLE*float(t)) + y_CENTRE,
                                       z_CENTRE] for t in range(0,TRAJ_STEPS)])

    ## 9) Aggresive trajectory 2 (Helical-trajectory faster)
    TARGET_POSITION[9, :] = np.array([[R_CIRCLE*np.cos(1.5*T_CIRCLE*float(t)) + x_CENTRE,
                                       R_CIRCLE*np.sin(1.5*T_CIRCLE*float(t)) + y_CENTRE,
                                       2*Z_RATE*float(t)/TRAJ_STEPS + z_CENTRE] for t in range(0,TRAJ_STEPS)])
    ## 10) Aggresive trajectory 3 (Figure-8 trajectory faster)
    for i in range(TRAJ_STEPS):  
        TARGET_POSITION[10,i,:] = np.array([[1*np.sin(0.5*2*np.pi*i/(TRAJ_STEPS/(5))),
                                      1*np.sin(2*np.pi*i/(TRAJ_STEPS/(5))),
                                      1.5*i/(2.5*SIM_FREQ)]])
        if (i>int(2.5*SIM_FREQ)): 
            TARGET_POSITION[10,i,:] = np.array([[1*np.sin(0.5*2*np.pi*i/(TRAJ_STEPS/(5))),
                                        1*np.sin(2*np.pi*i/(TRAJ_STEPS/(5))),
                                        1+ 0.5*np.cos(2*np.pi*(i-2.5*SIM_FREQ)/(TRAJ_STEPS/5))]])

    ## 11) Steps trajectory

    TARGET_POSITION[11,:,:] = np.array([traj_ones,
                                   traj_ones,
                                   traj_ones]).T
    for i in range(TRAJ_STEPS):
        # TARGET_POSITION[0,i,:] = np.multiply(np.array([0.5,-0.5,1]),TARGET_POSITION[0,i,:])
        if i<=int(2.5*SIM_FREQ):
            TARGET_POSITION[11,i,:] = np.multiply(np.array([0.5,-0.5,1]),TARGET_POSITION[11,i,:])
        if i>int(2.5*SIM_FREQ) and i<=int(5*SIM_FREQ):
            TARGET_POSITION[11,i,:] = np.multiply(np.array([0,-0.5,1]),TARGET_POSITION[11,i,:])
        if i>int(5*SIM_FREQ) and i<=int(8.5*SIM_FREQ):
            TARGET_POSITION[11,i,:] = np.multiply(np.array([0,-0.5,0.5]),TARGET_POSITION[11,i,:])
        if i>int(8.5*SIM_FREQ) and i<=int(11*SIM_FREQ):
            TARGET_POSITION[11,i,:] = np.multiply(np.array([0,0,1]),TARGET_POSITION[11,i,:])
        if i>int(11*SIM_FREQ):
            TARGET_POSITION[11,i,:] = np.multiply(np.array([1,0,1]),TARGET_POSITION[11,i,:])

    ## 12) Square trajectory (XY)
    traj_ones = np.ones(TRAJ_STEPS)

    TARGET_POSITION[12,:,:] = np.array([traj_ones,
                                   traj_ones,
                                   traj_ones]).T

    for i in range(TRAJ_STEPS):
        if i<=int(3*SIM_FREQ):
            TARGET_POSITION[12,i,:] = np.multiply(np.array([0.0,0.0,0.5]),TARGET_POSITION[12,i,:])
        if i>int(3*SIM_FREQ) and i<=int(6*SIM_FREQ):
            TARGET_POSITION[12,i,:] = np.array([1*(i-int(3*SIM_FREQ))/(int(6*SIM_FREQ)-int(3*SIM_FREQ)),0.0, 0.5])
        if i>int(6*SIM_FREQ) and i<=int(9*SIM_FREQ):
            TARGET_POSITION[12,i,:] = np.array([1,1*(i-int(6*SIM_FREQ))/(int(9*SIM_FREQ)-int(6*SIM_FREQ)), 0.5])
        if i>int(9*SIM_FREQ) and i<=int(12*SIM_FREQ):
            TARGET_POSITION[12,i,:] = np.array([1-1*(i-int(9*SIM_FREQ))/(int(12*SIM_FREQ)-int(9*SIM_FREQ)),1, 0.5])
        if i>int(12*SIM_FREQ):
            TARGET_POSITION[12,i,:] = np.array([0.0,1-1*(i-int(12*SIM_FREQ))/(int(16*SIM_FREQ)-int(12*SIM_FREQ)), 0.5])
    
    ## 13) Polinomial - 5th degree

    T = EPISODE_LEN_SEC
    X = np.array(([0,0,0,0,0,1],[T**5,T**4,T**3,T**2,T,1],[0,0,0,0,1,0],[5*T**4,4*T**3,3*T**2,2*T,1,0],[0,0,0,2,0,0],[20*T**3,12*T**2,6*T,2,0,0]))
    Init_Cond = np.array(([0,1.5,0,0,0,0]))
    Xinv = np.linalg.inv(X)
    Coef = np.dot(Xinv,Init_Cond)
    A,B,C,D,E,F = Coef[0],Coef[1],Coef[2],Coef[3],Coef[4],Coef[5]

    t = np.linspace(0,T,TRAJ_STEPS)

    for i in range(TRAJ_STEPS):
        TARGET_POSITION[13,i,:]  = np.array([A*t[i]**5 + B*t[i]**4 + C*t[i]**3 + D*t[i]**2 + E*t[i] + F,-(A*t[i]**5 + B*t[i]**4 + C*t[i]**3 + D*t[i]**2 + E*t[i] + F),0.5])

    ## 14) Multi-segment trajectory -  linear motion and polynomial blends

    time_seg = 2 # duration of each segment
    T, dt = EPISODE_LEN_SEC,TIMESTEP  # episode duration, time step

    TARGET_POSITION[14, :]  = MultiSeg(time_seg,T,dt)   
    
    ## TARGET VELOCITY and TARGET ACCELERATION (numerical differentiation)
    TARGET_VELOCITY = np.zeros(TARGET_POSITION.shape)
    TARGET_ACCELERATION = np.zeros(TARGET_POSITION.shape)

    for i in range(NUM_SET_TRAJ):
        TARGET_VELOCITY[i,1:,:]     = (TARGET_POSITION[i,1:, :] - TARGET_POSITION[i,0:-1, :]) / TIMESTEP
        TARGET_ACCELERATION[i,1:,:] = (TARGET_VELOCITY[i,1:, :] - TARGET_VELOCITY[i,0:-1, :]) / TIMESTEP

    return TARGET_POSITION, TARGET_VELOCITY,TARGET_ACCELERATION

########################################################
def MultiSeg(time_seg,T,dt):

    num_seg = int(T/time_seg)
    Tsegment = time_seg * np.ones((num_seg,))

    viapoints = np.zeros((3,num_seg)).T # waypoints path
    amplitude = 2
    viapoints = np.random.uniform(-amplitude*np.ones((3,num_seg)),amplitude*np.ones((3,num_seg))).T
    viapoints[:,2] = np.random.uniform(0.1*np.ones(num_seg),2.0*np.ones(num_seg)) 
    pos_0, vel_0, vel_f = np.random.uniform([-1,-1,0.1],[1,1,1]).T, np.zeros((3,)).T, np.zeros((3,)).T #q0, qd0, qdmax

    #time_seg is given instead
    #vel_max = 2.0 + np.zeros((3,)) #qdmax
    Tacc = 1*np.ones((num_seg,)).T# Acceleration time (seconds) Tsegment > Tacc

    pos_prev, vel_prev = pos_0, vel_0

    pos_g = np.zeros((0, 3))  # keep track of time

    for seg in range(num_seg):
        pos_next = viapoints[seg,:]  # current target

        # set the blend time, just half an interval for the first segment
        tacc = Tacc[seg]
        tacc, tacc2 = math.ceil(tacc / dt) * dt, math.ceil(tacc / 2 / dt) * dt
        taccx = (tacc2 if seg == 0 else tacc)

        dpos = pos_next - pos_prev  
        # create the trajectories for this segment
        tseg = Tsegment[seg] 
        pos_d = dpos / tseg # linear velocity from qprev to qnext
        # add the blend polynomial
        if taccx > 0:
            pos_b = jointTraj(pos_0,
                       pos_prev + tacc2 * pos_d,
                       np.arange(0,taccx+dt,dt),
                       vel_0=vel_prev,
                       vel_1=pos_d
            )
            pos_g = np.vstack([pos_g, pos_b[1:, :]])

        # add the linear part, from tacc/2+dt to tseg-tacc/2
        for t in np.arange(tacc2 + dt, tseg - tacc2 + dt, dt):
            s = t / tseg
            pos_0 = (1 - s) * pos_prev + s * pos_next  # linear step
            pos_g = np.vstack([pos_g, pos_0])

        pos_prev, vel_prev = pos_next, pos_d  # next target becomes previous target

    # add the final blend
    if tacc2 > 0:
        pos_b = jointTraj(pos_0,
                   pos_next,
                   np.arange(0, tacc2+dt, dt),
                   vel_0=vel_prev, vel_1=vel_f)
        pos_g = np.vstack([pos_g, pos_b[1:, :]])

    TARGET_POSITION = pos_g

    return TARGET_POSITION


def jointTraj(pos_0, pos_f, t, vel_0=None, vel_1=None):

    tscal = max(t)
    ts = t.flatten() / tscal

    # compute the polynomial coefficients
    A = 6 * (pos_f - pos_0) - 3 * (vel_1 + vel_0) * tscal
    B = -15 * (pos_f - pos_0) + (8 * vel_0 + 7 * vel_1) * tscal
    C = 10 * (pos_f - pos_0) - (6 * vel_0 + 4 * vel_1) * tscal
    E = vel_0 * tscal  # as the t vector has been normalized
    F = pos_0

    tt = np.array([ts**5, ts**4, ts**3, ts**2, ts, np.ones(ts.shape)]).T
    coeffs = np.array([A, B, C, np.zeros(A.shape), E, F])
    
    return np.matmul(tt,coeffs)
