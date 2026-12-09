/**
 * pag_nn.h - actor MLP description and inference.
 *
 * The actor is the SB3 `create_mlp(..., activation_fn=Tanh, squash_output=True)`
 * stack, i.e. Linear -> Tanh -> Linear -> Tanh -> Linear -> Tanh.  Note the
 * tanh on the *output* layer: it comes from squash_output and is what bounds
 * the correction to [-1, 1] before phi scales it to [-phi, phi].
 */
#ifndef PAG_NN_H
#define PAG_NN_H

#include <stdint.h>

#include "pag_config.h"
#include "pag_weights.h"

typedef enum {
  PAG_KIND_TD3 = 0,  /* a = tanh(MLP(obs))                                   */
  PAG_KIND_PAG = 1,  /* a = clip(a_pid + phi * tanh(MLP([obs, a_pid])), ±1)  */
} pag_kind_t;

typedef struct {
  uint8_t id;
  uint8_t kind;      /* pag_kind_t */
  float   phi;       /* PAG bound; 0 for a plain TD3 actor */
  uint8_t n_in;
  uint8_t n_h1;
  uint8_t n_h2;
  uint8_t n_out;
  const float *w0;   /* [n_h1][n_in]  row-major */
  const float *b0;   /* [n_h1]                  */
  const float *w1;   /* [n_h2][n_h1]            */
  const float *b1;   /* [n_h2]                  */
  const float *w2;   /* [n_out][n_h2]           */
  const float *b2;   /* [n_out]                 */
  const char *tag;
} pag_model_t;

/** Indexed by variant id; NULL where the variant has no network. */
extern const pag_model_t *const pag_models[PAG_GEN_N_VARIANTS];

#if PAG_NEEDS_NETWORK

/** Forward pass. `in` has m->n_in entries, `out` has m->n_out. */
void pagNnInfer(const pag_model_t *m, const float *in, float *out);

#else /* PID-only image: no MLP kernel linked in */

static inline void pagNnInfer(const pag_model_t *m, const float *in, float *out)
{
  (void)m;
  (void)in;
  for (int i = 0; i < PAG_ACT_DIM; i++) {
    out[i] = 0.0f;
  }
}

#endif

#endif /* PAG_NN_H */
