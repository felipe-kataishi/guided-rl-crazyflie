#include <math.h>
#include <stddef.h>

#include "pag_config.h"
#include "pag_nn.h"

#if PAG_NEEDS_NETWORK

/* Activation scratch, sized by the widest enabled layer.  Static rather than
 * on the stack: the stabilizer task's stack is small and a [64,64] model would
 * otherwise put 512 bytes of locals on it. */
static float layer_a[PAG_GEN_MAX_WIDTH];
static float layer_b[PAG_GEN_MAX_WIDTH];

/* out[i] = tanh(b[i] + sum_j w[i][j] * in[j])
 *
 * The weight row is contiguous, so the inner loop walks flash sequentially,
 * which is what the F4's ART prefetcher handles well. */
static void denseTanh(const float *w, const float *b, const float *in,
                      float *out, int n_in, int n_out)
{
  for (int i = 0; i < n_out; i++) {
    const float *row = w + (size_t)i * (size_t)n_in;
    float acc = b[i];
    for (int j = 0; j < n_in; j++) {
      acc += row[j] * in[j];
    }
    out[i] = tanhf(acc);
  }
}

void pagNnInfer(const pag_model_t *m, const float *in, float *out)
{
  denseTanh(m->w0, m->b0, in,      layer_a, m->n_in, m->n_h1);
  denseTanh(m->w1, m->b1, layer_a, layer_b, m->n_h1, m->n_h2);
  denseTanh(m->w2, m->b2, layer_b, out,     m->n_h2, m->n_out);
}

#else  /* !PAG_NEEDS_NETWORK */

/* PID-only image: no MLP kernel, no activation buffers. */
typedef int pag_nn_unused_t;

#endif /* PAG_NEEDS_NETWORK */
