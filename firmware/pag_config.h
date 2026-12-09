/**
 * pag_config.h - compile-time configuration for the onboard PAG benchmark.
 *
 * Every constant here mirrors a value in the training environment.  The
 * reference is given in the comment; if the environment is retrained with
 * different limits these must be updated or the policy will see a differently
 * scaled observation than the one it was trained on.
 *
 * Sources:
 *   gym_pybullet_drones/envs/WaypointTrackingAviary.py  (normalisation limits)
 *   gym_pybullet_drones/envs/BaseAviary.py              (mass, gravity, KF/KM)
 *   gym_pybullet_drones/assets/cf2x.urdf                (KF, KM, thrust2weight)
 *   gym_pybullet_drones/envs/expert/PIDController.py    (guide gains)
 */
#ifndef PAG_CONFIG_H
#define PAG_CONFIG_H

/* ------------------------------------------------------------------------ */
/* Build-time variant selection                                             */
/* ------------------------------------------------------------------------ */
/*
 * PAG_VARIANT < 0  : compile every controller, selectable at runtime through
 *                    the `pag.ctrl` parameter.  This is the build used for the
 *                    flight test and for the in-situ timing measurement.
 * PAG_VARIANT == k : compile only variant k.  tools/build_variants.py rewrites
 *                    pag_build.h to measure the flash/RAM cost of one
 *                    controller in isolation.
 *
 * Variant 0 (the stock Crazyflie PID) carries no generated code, so it is the
 * natural baseline to subtract when attributing flash to a policy.
 */
#include "pag_build.h"

#ifndef PAG_VARIANT
#define PAG_VARIANT (-1)
#endif

#if PAG_VARIANT < 0
#define PAG_MODEL_ENABLED(k) 1
#define PAG_ALL_VARIANTS     1
#else
#define PAG_MODEL_ENABLED(k) ((k) == (PAG_VARIANT))
#define PAG_ALL_VARIANTS     0
#endif

/* Variant ids - must match pag_variants.py */
#define PAG_VAR_CF_PID     0
#define PAG_VAR_SIM_PID    1
#define PAG_VAR_TD3_64_64  2
#define PAG_VAR_PAG_64_64  3
#define PAG_VAR_PAG_32_32  4
#define PAG_VAR_PAG_32_15  5
#define PAG_VAR_PAG_16_16  6
#define PAG_VAR_PAG_16_8   7

/*
 * The guide PID is shared by the "PID alone" variant and by every PAG variant,
 * but it is dead weight for the plain TD3 actor.  Compiling it out of the
 * TD3-only image keeps the per-variant flash figures honest.
 */
#if PAG_ALL_VARIANTS || (PAG_VARIANT == PAG_VAR_SIM_PID) || \
    (PAG_VARIANT >= PAG_VAR_PAG_64_64 && PAG_VARIANT <= PAG_VAR_PAG_16_8)
#define PAG_NEEDS_GUIDE 1
#else
#define PAG_NEEDS_GUIDE 0
#endif

/* Likewise, an image that only contains the PID does not need the MLP kernel. */
#if PAG_ALL_VARIANTS || (PAG_VARIANT >= PAG_VAR_TD3_64_64)
#define PAG_NEEDS_NETWORK 1
#else
#define PAG_NEEDS_NETWORK 0
#endif

/* ------------------------------------------------------------------------ */
/* Observation / action layout (ObservationType.KIN_V2, ActionType.SRT)     */
/* ------------------------------------------------------------------------ */
/*
 *  idx  0.. 2  normalised position error (target - current)
 *  idx  3.. 5  roll, pitch (/MAX_PITCH_ROLL), yaw (/pi)
 *  idx  6.. 8  linear velocity / MAX_LIN_VEL
 *  idx  9..11  angular velocity / MAX_ANG_VEL
 *  idx 12..14  normalised position error at t-2
 *  idx 15..17  normalised position error at t-1
 *  idx 18..20  target position / MAX_XY
 *  idx 21..23  target velocity / MAX_LIN_VEL
 */
#define PAG_OBS_DIM        24
#define PAG_ACT_DIM         4
#define PAG_ERR_HISTORY     2   /* BaseRLAviary.STATES_BUFFER_SIZE */
#define PAG_PAST_ERR_DIM    3   /* BaseRLAviary.PAST_ERROR_STATES_SIZE */

/* ------------------------------------------------------------------------ */
/* Control rate                                                             */
/* ------------------------------------------------------------------------ */
/*
 * The agents were trained with WaypointTrackingAviary(ctrl_freq=60).  The
 * stabilizer loop runs at 1 kHz, and 1000/60 is not an integer, so the policy
 * is triggered by a Bresenham-style accumulator: it fires exactly 60 times per
 * second with the period alternating between 16 and 17 ms.  The guide PID uses
 * the nominal 1/60 s timestep it was tuned with.  The motor command is held
 * between policy ticks, which is exactly what the simulator does (it holds the
 * action for PYB_STEPS_PER_CTRL physics steps).
 */
#define PAG_CTRL_RATE_HZ   60
#define PAG_CTRL_DT        (1.0f / (float)PAG_CTRL_RATE_HZ)

/* ------------------------------------------------------------------------ */
/* Observation normalisation - WaypointTrackingAviary.__init__              */
/* ------------------------------------------------------------------------ */
#define PAG_MAX_XY          10.0f
#define PAG_MAX_Z           10.0f
#define PAG_MAX_LIN_VEL      3.0f
#define PAG_MAX_ANG_VEL     (500.0f / 180.0f * (float)M_PI)   /* rad/s */
#define PAG_MAX_PITCH_ROLL  (85.0f / 180.0f * (float)M_PI)    /* rad   */

/* ------------------------------------------------------------------------ */
/* Simulated airframe - BaseAviary + cf2x.urdf                              */
/* ------------------------------------------------------------------------ */
#define PAG_MASS             0.027f        /* kg,  cf2x.urdf                */
#define PAG_G                9.8f          /* m/s2, BaseAviary.self.G       */
#define PAG_GRAVITY          (PAG_MASS * PAG_G)                /* N        */
#define PAG_THRUST2WEIGHT    2.25f         /* cf2x.urdf                     */
#define PAG_MAX_THRUST       (PAG_THRUST2WEIGHT * PAG_GRAVITY) /* N, total  */
#define PAG_KF               3.16e-10f     /* N / rpm^2, cf2x.urdf          */
#define PAG_KM               7.94e-12f     /* Nm / rpm^2, cf2x.urdf         */

/* Bitcraze motor system identification, reused verbatim by the simulated PID */
#define PAG_PWM2RPM_SCALE    0.2685f
#define PAG_PWM2RPM_CONST    4070.3f
#define PAG_MIN_PWM          20000.0f
#define PAG_MAX_PWM          65535.0f

/* ------------------------------------------------------------------------ */
/* Guide PID gains - PIDController.py with PID_choice = 1 ("well tuned")    */
/* ------------------------------------------------------------------------ */
#define PAG_P_FOR_XY         0.45f
#define PAG_P_FOR_Z          1.0f
#define PAG_I_FOR_XYZ        0.03f
#define PAG_D_FOR_XY         0.1f
#define PAG_D_FOR_Z          0.45f

#define PAG_P_TOR_XY         70000.0f
#define PAG_P_TOR_Z          60000.0f
#define PAG_I_TOR_XY         0.0f
#define PAG_I_TOR_Z          500.0f
#define PAG_D_TOR_XY         20000.0f
#define PAG_D_TOR_Z          12000.0f

/*
 * Where the guide's attitude-rate term gets its rate.
 *
 * PIDController.py computes it as (rpy - last_rpy) / dt.  In PyBullet the
 * attitude is exact, so that finite difference is a clean rate measurement.
 * On hardware it is a Kalman estimate: differentiating it at 60 Hz amplifies
 * the estimate's jitter 60x, and D_COEFF_TOR of 20000 turns ~0.1 deg of jitter
 * into ~2000 torque units -- enough to saturate the +-3200 clip and shake the
 * airframe apart.
 *
 * The gyro measures the same quantity directly and far more cleanly, and it is
 * already part of the observation (indices 9..11), so using it keeps the guide
 * inside its "observation in, action out" contract.  Near hover the Euler rates
 * and the body rates agree to within a few percent.
 *
 * FROM_ATTITUDE reproduces the training code bit for bit and is what
 * tools/verify_c_vs_python.py checks.  FROM_GYRO is what flies.
 */
#define PAG_RATE_FROM_ATTITUDE 0
#define PAG_RATE_FROM_GYRO     1
#define PAG_RATE_SOURCE_DEFAULT PAG_RATE_FROM_GYRO

#define PAG_INT_POS_LIMIT    2.0f     /* clip on integral_pos_e (x, y)      */
#define PAG_INT_POS_Z_LIMIT  0.15f    /* clip on integral_pos_e (z)         */
#define PAG_INT_RPY_LIMIT    1500.0f  /* clip on integral_rpy_e (z)         */
#define PAG_INT_RPY_XY_LIMIT 1.0f     /* clip on integral_rpy_e (x, y)      */
#define PAG_TORQUE_LIMIT     3200.0f

/* ------------------------------------------------------------------------ */
/* Mixing back to the firmware's power distribution                         */
/* ------------------------------------------------------------------------ */
/*
 * The policies output four individual rotor thrusts, but powerDistributionForce
 * (controlModeForce) is "not implemented yet" for the quadrotor platform in the
 * 2025.02 firmware.  Instead the rotor forces are folded into the equivalent
 * (thrust, torque) triple and handed over as controlModeForceTorque, which
 * powerDistributionForceTorque inverts exactly back into the same four rotor
 * forces before applying Bitcraze's own PWM/thrust calibration.  Both constants
 * below must therefore match power_distribution_quadrotor.c.
 */
#define PAG_THRUST_TO_TORQUE 0.005964552f  /* power_distribution_quadrotor.c */
/* ARM_LENGTH comes from platform_defaults.h (0.046 m on the CF2.1) */

/* ------------------------------------------------------------------------ */
/* Airframe scaling                                                         */
/* ------------------------------------------------------------------------ */
/*
 * Battery droop needs no handling here: stabilizer.c runs every motor command
 * through batteryCompensation() -> motorsCompensateBatteryVoltage(), and
 * CONFIG_ENABLE_THRUST_BAT_COMPENSATED is set in this build.  That happens
 * downstream of the controller, so the policies get exactly the same voltage
 * correction as the stock PID.
 *
 * Mass is a different matter, and it needs two scales rather than one, because
 * the two dynamics scale differently:
 *
 *   translational   a = sum(f) / m     -> collective must scale by m_real/m_sim
 *   rotational      alpha = tau / J    -> torques must scale by J_real/J_sim
 *
 * A Lighthouse deck adds mass near the centre, so J grows proportionally less
 * than m does; using one scale for both would over-drive the attitude loop.
 * PAG_TORQUE_SCALE_DEFAULT is therefore 1.0 and left to be tuned separately.
 */
#define PAG_THRUST_SCALE_DEFAULT 1.0f
#define PAG_TORQUE_SCALE_DEFAULT 1.0f

/* Bounds on the online thrust-bias estimate. Below the lower bound the drone
 * would be under-thrusted; above the upper one something is badly wrong. */
#define PAG_THR_SCALE_MIN 0.70f
#define PAG_THR_SCALE_MAX 1.60f
/* Adaptation gain, in scale units per metre of altitude error per second.
 * 1.0 corrects a 15 % bias in roughly 5 s at a 3 cm sag. */
#define PAG_ADAPT_GAIN_DEFAULT 1.0f

/* ------------------------------------------------------------------------ */
/* Safety                                                                   */
/* ------------------------------------------------------------------------ */
/* Refuse to leave the stock PID below this altitude (m) - prevents a switch
 * on the ground or during the first instants of the takeoff. */
#define PAG_MIN_SWITCH_ALTITUDE 0.15f
/* Fall back to the stock PID if the policy produces a non-finite action. */
#define PAG_MAX_NONFINITE 1

/* STM32F405 core clock, used to convert DWT cycles to microseconds. */
#define PAG_CPU_HZ 168000000u

#endif /* PAG_CONFIG_H */
