/**
 * pag_policy.h - glue between observation, guide and network.
 *
 * Mirrors gym_pybullet_drones/centered_td3/policies.py:TD3Policy._predict():
 *
 *     a_guide = scale_action(local_expert.get_action(obs))   # identity, the
 *                                                            # guide already
 *                                                            # returns [-1, 1]
 *     a = clip(a_guide + actor(obs, a_guide), -1, 1)
 *
 * with actor(obs, a) = phi * tanh(MLP([obs, a])).
 *
 * The four stages are exposed separately so the caller can time each of them
 * without the cycle counter calls showing up inside the measured sections.
 */
#ifndef PAG_POLICY_H
#define PAG_POLICY_H

#include <stdint.h>

#include "pag_config.h"
#include "pag_nn.h"
#include "pag_obs.h"
#include "pag_pid.h"

typedef struct {
  uint8_t variant;
  const pag_model_t *model;   /* NULL for cf_pid / sim_pid */

  /* Scales the network's correction before it is added to the guide, i.e. the
   * effective bound becomes phi_scale * phi instead of phi.  1.0 is the policy
   * as trained; lower values let the learned authority be ramped up from the
   * guide alone, which is the only safe way to find where the correction stops
   * transferring to hardware. Ignored by the guide-less TD3 actor. */
  float phi_scale;

  pag_obs_t obs_state;
  pag_pid_t pid;

  float obs[PAG_OBS_DIM];
  float nn_in[PAG_GEN_MAX_INPUT];
  float guide[PAG_ACT_DIM];
  float correction[PAG_ACT_DIM];
  float action[PAG_ACT_DIM];
} pag_policy_t;

/** Select a variant and clear all controller state. Returns 0 on success. */
int pagPolicyReset(pag_policy_t *p, uint8_t variant);

/** PAG_RATE_FROM_ATTITUDE (matches training) or PAG_RATE_FROM_GYRO (flies). */
void pagPolicySetRateSource(pag_policy_t *p, int source);

/** Scale on the network correction; 1.0 is the policy as trained. */
void pagPolicySetPhiScale(pag_policy_t *p, float scale);

/** True if `variant` is compiled into this firmware image. */
int pagPolicyAvailable(uint8_t variant);

/* --- individually timed stages ------------------------------------------ */
void pagPolicyObserve(pag_policy_t *p,
                      const float pos[3], const float vel[3],
                      const float rpy[3], const float omega[3],
                      const float target_pos[3], const float target_vel[3]);
void pagPolicyGuide(pag_policy_t *p);
void pagPolicyNetwork(pag_policy_t *p);
void pagPolicyCombine(pag_policy_t *p);

/** All four stages in order. Returns 0 if `action` is finite, -1 otherwise. */
int pagPolicyStep(pag_policy_t *p,
                  const float pos[3], const float vel[3],
                  const float rpy[3], const float omega[3],
                  const float target_pos[3], const float target_vel[3]);

/** Convert the normalised action to per-rotor thrust in newtons. */
void pagActionToThrust(const float action[PAG_ACT_DIM], float thrust_n[PAG_ACT_DIM]);

#endif /* PAG_POLICY_H */
