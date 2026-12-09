#include <math.h>
#include <string.h>

#include "pag_pid.h"

#if PAG_NEEDS_GUIDE

/* CF2X mixer, PIDController.py:MIXER_MATRIX.  pwm_m = thrust + MIXER[m] . tau */
static const float MIXER[PAG_ACT_DIM][3] = {
  { -0.5f, -0.5f, -1.0f },
  { -0.5f,  0.5f,  1.0f },
  {  0.5f,  0.5f, -1.0f },
  {  0.5f, -0.5f,  1.0f },
};

static const float P_FOR[3] = { PAG_P_FOR_XY, PAG_P_FOR_XY, PAG_P_FOR_Z };
static const float I_FOR[3] = { PAG_I_FOR_XYZ, PAG_I_FOR_XYZ, PAG_I_FOR_XYZ };
static const float D_FOR[3] = { PAG_D_FOR_XY, PAG_D_FOR_XY, PAG_D_FOR_Z };
static const float P_TOR[3] = { PAG_P_TOR_XY, PAG_P_TOR_XY, PAG_P_TOR_Z };
static const float I_TOR[3] = { PAG_I_TOR_XY, PAG_I_TOR_XY, PAG_I_TOR_Z };
static const float D_TOR[3] = { PAG_D_TOR_XY, PAG_D_TOR_XY, PAG_D_TOR_Z };

static float clipf(float v, float lo, float hi)
{
  if (v < lo) return lo;
  if (v > hi) return hi;
  return v;
}

static void cross3(const float a[3], const float b[3], float out[3])
{
  out[0] = a[1] * b[2] - a[2] * b[1];
  out[1] = a[2] * b[0] - a[0] * b[2];
  out[2] = a[0] * b[1] - a[1] * b[0];
}

static float norm3(const float a[3])
{
  return sqrtf(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
}

/* R = Rz(yaw) * Ry(pitch) * Rx(roll), which is what PyBullet's
 * getQuaternionFromEuler/getMatrixFromQuaternion pair produces for an
 * [roll, pitch, yaw] triple (verified numerically against pybullet). */
static void rotFromRpy(const float rpy[3], float R[3][3])
{
  const float cr = cosf(rpy[0]), sr = sinf(rpy[0]);
  const float cp = cosf(rpy[1]), sp = sinf(rpy[1]);
  const float cy = cosf(rpy[2]), sy = sinf(rpy[2]);

  R[0][0] = cy * cp; R[0][1] = cy * sp * sr - sy * cr; R[0][2] = cy * sp * cr + sy * sr;
  R[1][0] = sy * cp; R[1][1] = sy * sp * sr + cy * cr; R[1][2] = sy * sp * cr - cy * sr;
  R[2][0] = -sp;     R[2][1] = cp * sr;                R[2][2] = cp * cr;
}

void pagPidReset(pag_pid_t *s)
{
  memset(s, 0, sizeof(*s));
}

void pagPidAction(pag_pid_t *s, const float obs[PAG_OBS_DIM],
                  float action[PAG_ACT_DIM])
{
  const float dt = PAG_CTRL_DT;

  /* ---------------------------------------------------------------- */
  /* De-normalise the observation, exactly as PIDControl.get_action()  */
  /* ---------------------------------------------------------------- */
  float pos_e[3], cur_rpy[3], cur_vel[3], target_vel[3];

  for (int i = 0; i < 3; i++) {
    pos_e[i] = obs[i] * PAG_MAX_XY;
    cur_vel[i] = obs[6 + i] * PAG_MAX_LIN_VEL;
    target_vel[i] = obs[21 + i] * PAG_MAX_LIN_VEL;
  }
  cur_rpy[0] = obs[3] * PAG_MAX_PITCH_ROLL;
  cur_rpy[1] = obs[4] * PAG_MAX_PITCH_ROLL;
  cur_rpy[2] = obs[5] * (float)M_PI;

  /* On the very first call after a reset the Python controller compares the
   * attitude against a zeroed last_rpy, which in the simulator is harmless
   * because an episode starts level.  Switching controller in mid-air is not,
   * so last_rpy is seeded with the current attitude: identical behaviour when
   * level, no 20000-gain derivative spike when it is not. */
  if (!s->primed) {
    memcpy(s->last_rpy, cur_rpy, sizeof(cur_rpy));
    s->primed = 1;
  }

  float R[3][3];
  rotFromRpy(cur_rpy, R);

  /* ---------------------------------------------------------------- */
  /* Position control - _PIDPositionControl()                         */
  /* ---------------------------------------------------------------- */
  float target_thrust[3];
  for (int i = 0; i < 3; i++) {
    const float vel_e = target_vel[i] - cur_vel[i];
    s->integral_pos_e[i] = clipf(s->integral_pos_e[i] + pos_e[i] * dt,
                                 -PAG_INT_POS_LIMIT, PAG_INT_POS_LIMIT);
    if (i == 2) {
      s->integral_pos_e[2] = clipf(s->integral_pos_e[2],
                                   -PAG_INT_POS_Z_LIMIT, PAG_INT_POS_Z_LIMIT);
    }
    target_thrust[i] = P_FOR[i] * pos_e[i]
                     + I_FOR[i] * s->integral_pos_e[i]
                     + D_FOR[i] * vel_e;
  }
  target_thrust[2] += PAG_GRAVITY;

  /* Collective thrust projected on the body z axis, then inverted through the
   * rotor model to a PWM count. */
  float scalar_thrust = target_thrust[0] * R[0][2]
                      + target_thrust[1] * R[1][2]
                      + target_thrust[2] * R[2][2];
  if (scalar_thrust < 0.0f) {
    scalar_thrust = 0.0f;
  }
  const float thrust_pwm =
      (sqrtf(scalar_thrust / (4.0f * PAG_KF)) - PAG_PWM2RPM_CONST) / PAG_PWM2RPM_SCALE;

  /* Desired body frame: z along the thrust vector, x as close as possible to
   * the target yaw direction (target yaw is 0, so target_x_c = [1, 0, 0]). */
  float target_z_ax[3], target_y_ax[3], target_x_ax[3];
  const float thrust_norm = norm3(target_thrust);
  if (thrust_norm > 1e-9f) {
    for (int i = 0; i < 3; i++) {
      target_z_ax[i] = target_thrust[i] / thrust_norm;
    }
  } else {
    target_z_ax[0] = 0.0f; target_z_ax[1] = 0.0f; target_z_ax[2] = 1.0f;
  }

  const float target_x_c[3] = { 1.0f, 0.0f, 0.0f };  /* cos(0), sin(0), 0 */
  cross3(target_z_ax, target_x_c, target_y_ax);
  const float y_norm = norm3(target_y_ax);
  if (y_norm > 1e-9f) {
    for (int i = 0; i < 3; i++) {
      target_y_ax[i] /= y_norm;
    }
  } else {
    /* Thrust axis parallel to x: degenerate, keep the world y axis. */
    target_y_ax[0] = 0.0f; target_y_ax[1] = 1.0f; target_y_ax[2] = 0.0f;
  }
  cross3(target_y_ax, target_z_ax, target_x_ax);

  /* Columns of the target rotation, i.e. np.vstack([x, y, z]).transpose() */
  float Rt[3][3];
  for (int i = 0; i < 3; i++) {
    Rt[i][0] = target_x_ax[i];
    Rt[i][1] = target_y_ax[i];
    Rt[i][2] = target_z_ax[i];
  }
  /* The Python code round-trips this matrix through
   * Rotation.from_matrix(...).as_euler('XYZ') and back in _PIDAttitudeControl.
   * Both directions are exact for a proper rotation matrix, so the conversion
   * is skipped here. */

  /* ---------------------------------------------------------------- */
  /* Attitude control - _PIDAttitudeControl()                         */
  /* ---------------------------------------------------------------- */
  /* rot_matrix_e = Rt^T R - R^T Rt */
  float rot_e[3];
  {
    float e[3][3];
    for (int i = 0; i < 3; i++) {
      for (int j = 0; j < 3; j++) {
        float a = 0.0f, b = 0.0f;
        for (int k = 0; k < 3; k++) {
          a += Rt[k][i] * R[k][j];
          b += R[k][i] * Rt[k][j];
        }
        e[i][j] = a - b;
      }
    }
    rot_e[0] = e[2][1];
    rot_e[1] = e[0][2];
    rot_e[2] = e[1][0];
  }

  float target_torques[3];
  for (int i = 0; i < 3; i++) {
    /* target_rpy_rates is zero, so the rate error is minus the measured rate.
     * See PAG_RATE_* in pag_config.h for why the gyro is the default source on
     * hardware even though the training code differentiates the attitude. */
    const float rate = (s->rate_source == PAG_RATE_FROM_GYRO)
                     ? obs[9 + i] * PAG_MAX_ANG_VEL
                     : (cur_rpy[i] - s->last_rpy[i]) / dt;
    const float rpy_rates_e = -rate;
    s->integral_rpy_e[i] = clipf(s->integral_rpy_e[i] - rot_e[i] * dt,
                                 -PAG_INT_RPY_LIMIT, PAG_INT_RPY_LIMIT);
    if (i < 2) {
      s->integral_rpy_e[i] = clipf(s->integral_rpy_e[i],
                                   -PAG_INT_RPY_XY_LIMIT, PAG_INT_RPY_XY_LIMIT);
    }
    target_torques[i] = -P_TOR[i] * rot_e[i]
                      + D_TOR[i] * rpy_rates_e
                      + I_TOR[i] * s->integral_rpy_e[i];
    target_torques[i] = clipf(target_torques[i], -PAG_TORQUE_LIMIT, PAG_TORQUE_LIMIT);
  }
  memcpy(s->last_rpy, cur_rpy, sizeof(cur_rpy));

  /* ---------------------------------------------------------------- */
  /* Mix, convert PWM -> RPM -> thrust, normalise to the action space  */
  /* ---------------------------------------------------------------- */
  for (int m = 0; m < PAG_ACT_DIM; m++) {
    float pwm = thrust_pwm
              + MIXER[m][0] * target_torques[0]
              + MIXER[m][1] * target_torques[1]
              + MIXER[m][2] * target_torques[2];
    pwm = clipf(pwm, PAG_MIN_PWM, PAG_MAX_PWM);

    const float rpm = PAG_PWM2RPM_SCALE * pwm + PAG_PWM2RPM_CONST;
    const float thrust = PAG_KF * rpm * rpm;
    /* thrusts_normalized = 8 * thrust / MAX_THRUST - 1, i.e. the inverse of
     * BaseRLAviary's SRT mapping thrust = (a + 1) / 2 * MAX_THRUST / 4. */
    action[m] = 8.0f * thrust / PAG_MAX_THRUST - 1.0f;
  }
}

#else  /* !PAG_NEEDS_GUIDE */

/* This image does not contain a guide (TD3-only build). Keep the translation
 * unit non-empty so the compiler has nothing to complain about. */
typedef int pag_pid_unused_t;

#endif /* PAG_NEEDS_GUIDE */
