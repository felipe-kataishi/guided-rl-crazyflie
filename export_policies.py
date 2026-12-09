#!/usr/bin/env python3
"""Export the trained actors to C arrays for the Crazyflie 2.1 firmware.

Reads the ``best_model.zip`` of every network-bearing variant in ``pag_variants.py``
and writes

    generated/pag_weights.c    weight/bias arrays + the model descriptor table
    generated/pag_weights.h    sizing macros used to dimension the inference buffers
    generated/pag_models.json  manifest (architecture, parameter count, flash bytes)

The checkpoints are opened with ``zipfile`` + ``torch.load`` directly instead of
``stable_baselines3.load`` so that the export does not need SB3, gymnasium, pybullet
or a CUDA device -- only ``torch`` on the CPU.

Weights are emitted in PyTorch's native ``[n_out][n_in]`` row-major layout so the
inference inner loop walks contiguous flash addresses (the STM32F405 has no data
cache; sequential reads are what the ART prefetcher is good at).

Usage
-----
    python3 export_policies.py [--repo-root ...] [--out-dir ...]
"""

import argparse
import io
import json
import os
import zipfile
from datetime import datetime

import torch

from pag_variants import (ACT_DIM, NN_VARIANTS, OBS_DIM, VARIANTS,
                          checkpoint_path, input_dim)

HERE = os.path.dirname(os.path.abspath(__file__))

#: SB3 stores the Centered-TD3 / TD3 actor as ``Sequential(Linear, Tanh, Linear, Tanh,
#: Linear, Tanh)``; indices 0/2/4 are the Linear layers.
LAYER_KEYS = [
    ("actor.mu.0.weight", "actor.mu.0.bias"),
    ("actor.mu.2.weight", "actor.mu.2.bias"),
    ("actor.mu.4.weight", "actor.mu.4.bias"),
]


def load_actor(checkpoint):
    """Return the three (weight, bias) numpy pairs of the actor MLP."""
    with zipfile.ZipFile(checkpoint) as z:
        state = torch.load(io.BytesIO(z.read("policy.pth")), map_location="cpu")
    layers = []
    for w_key, b_key in LAYER_KEYS:
        if w_key not in state:
            raise KeyError("%s missing from %s" % (w_key, checkpoint))
        w = state[w_key].detach().cpu().numpy().astype("float32")
        b = state[b_key].detach().cpu().numpy().astype("float32")
        layers.append((w, b))
    return layers


def fmt_float(x):
    """float32 round-trip safe literal with an ``f`` suffix (no double promotion)."""
    return "%.9gf" % float(x)


def emit_matrix(name, w):
    n_out, n_in = w.shape
    lines = ["static const float %s[%d][%d] = {" % (name, n_out, n_in)]
    for row in w:
        lines.append("  {" + ",".join(fmt_float(v) for v in row) + "},")
    lines.append("};")
    return "\n".join(lines)


def emit_vector(name, b):
    return "static const float %s[%d] = {%s};" % (
        name, b.shape[0], ",".join(fmt_float(v) for v in b)
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default=os.path.join(HERE, "firmware", "generated"))
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    manifest = {
        "generated": datetime.now().isoformat(timespec="seconds"),
        "obs_dim": OBS_DIM,
        "act_dim": ACT_DIM,
        "variants": [],
    }

    body, table, max_in, max_width = [], [], 0, 0

    for variant in VARIANTS:
        entry = {
            "id": variant.id,
            "tag": variant.tag,
            "kind": variant.kind,
            "label": variant.label,
            "phi": variant.phi,
            "checkpoint": variant.checkpoint,
        }

        if variant not in NN_VARIANTS:
            entry.update(arch=None, n_params=0, weight_bytes=0)
            manifest["variants"].append(entry)
            table.append("  NULL,  /* %d %s: no network */" % (variant.id, variant.tag))
            continue

        checkpoint = checkpoint_path(variant, HERE)
        if not os.path.isfile(checkpoint):
            raise SystemExit("[ERROR] checkpoint not found: %s" % checkpoint)

        layers = load_actor(checkpoint)
        (w0, b0), (w1, b1), (w2, b2) = layers

        expected_in = input_dim(variant)
        if w0.shape[1] != expected_in:
            raise SystemExit(
                "[ERROR] %s: checkpoint expects %d inputs but the firmware builds %d "
                "(obs %d + guide %d). Wrong checkpoint for this variant?"
                % (variant.tag, w0.shape[1], expected_in, OBS_DIM,
                   ACT_DIM if variant.kind == "pag" else 0))
        if w2.shape[0] != ACT_DIM:
            raise SystemExit("[ERROR] %s: output dim %d != %d"
                             % (variant.tag, w2.shape[0], ACT_DIM))

        n_params = sum(int(a.size) for a in (w0, b0, w1, b1, w2, b2))
        arch = [int(w0.shape[0]), int(w1.shape[0])]
        max_in = max(max_in, int(w0.shape[1]))
        max_width = max(max_width, arch[0], arch[1], ACT_DIM)

        p = variant.tag
        body.append("""
/* ------------------------------------------------------------------ */
/* %d: %s -- %s                                                        */
/* %s                                                                  */
/* ------------------------------------------------------------------ */
#if PAG_MODEL_ENABLED(%d)
%s
%s
%s
%s
%s
%s

static const pag_model_t pag_model_%s = {
  .id = %d, .kind = %s, .phi = %sf,
  .n_in = %d, .n_h1 = %d, .n_h2 = %d, .n_out = %d,
  .w0 = (const float *)%s_w0, .b0 = %s_b0,
  .w1 = (const float *)%s_w1, .b1 = %s_b1,
  .w2 = (const float *)%s_w2, .b2 = %s_b2,
  .tag = "%s",
};
#endif""" % (
            variant.id, variant.tag, variant.label, variant.checkpoint, variant.id,
            emit_matrix(p + "_w0", w0), emit_vector(p + "_b0", b0),
            emit_matrix(p + "_w1", w1), emit_vector(p + "_b1", b1),
            emit_matrix(p + "_w2", w2), emit_vector(p + "_b2", b2),
            p, variant.id,
            "PAG_KIND_PAG" if variant.kind == "pag" else "PAG_KIND_TD3",
            repr(variant.phi),
            w0.shape[1], arch[0], arch[1], ACT_DIM,
            p, p, p, p, p, p, p,
        ))

        table.append("""#if PAG_MODEL_ENABLED(%d)
  &pag_model_%s,
#else
  NULL,
#endif""" % (variant.id, p))

        entry.update(arch=arch, n_in=int(w0.shape[1]), n_params=n_params,
                     weight_bytes=4 * n_params)
        manifest["variants"].append(entry)
        print("  %-12s %-20s in=%2d arch=%-9s params=%5d  %6.2f KiB"
              % (variant.tag, variant.label, w0.shape[1], str(arch), n_params,
                 4 * n_params / 1024.0))

    header = """/* GENERATED by export_policies.py -- do not edit.
 * %s
 */
#ifndef PAG_WEIGHTS_H
#define PAG_WEIGHTS_H

/* Largest input vector and widest layer across every *enabled* model.  Used to
 * size the static activation scratch buffers in pag_nn.c. */
#define PAG_GEN_MAX_INPUT   %d
#define PAG_GEN_MAX_WIDTH   %d
#define PAG_GEN_N_VARIANTS  %d

#endif /* PAG_WEIGHTS_H */
""" % (manifest["generated"], max_in, max_width, len(VARIANTS))

    source = """/* GENERATED by export_policies.py -- do not edit.
 * %s
 *
 * Actor weights for the Crazyflie 2.1 onboard benchmark.  Layout is PyTorch
 * native row-major [n_out][n_in]; see pag_nn.c for the matching inner loop.
 */
#include <stddef.h>

#include "pag_config.h"
#include "pag_nn.h"
%s

const pag_model_t *const pag_models[PAG_GEN_N_VARIANTS] = {
%s
};
""" % (manifest["generated"], "\n".join(body), "\n".join(table))

    with open(os.path.join(args.out_dir, "pag_weights.h"), "w") as f:
        f.write(header)
    with open(os.path.join(args.out_dir, "pag_weights.c"), "w") as f:
        f.write(source)
    with open(os.path.join(args.out_dir, "pag_models.json"), "w") as f:
        json.dump(manifest, f, indent=2)

    print("\nWrote %s/{pag_weights.c,pag_weights.h,pag_models.json}" % args.out_dir)
    print("max input = %d, max layer width = %d" % (max_in, max_width))


if __name__ == "__main__":
    main()
