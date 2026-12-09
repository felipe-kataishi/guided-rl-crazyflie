#!/usr/bin/env python3
"""Measure the flash and RAM footprint of each controller.

Builds one firmware image per variant (by rewriting firmware/pag_build.h) and
reports, for every one of them:

  text/data/bss          from arm-none-eabi-size on the ELF
  flash, ram             the figures the firmware's own build summary prints
  d_flash, d_ram         difference against the variant-0 image, i.e. what the
                         controller actually costs on top of the out-of-tree
                         scaffolding
  weight_bytes           float32 parameters of the actor (from the manifest)
  code_bytes             d_flash - weight_bytes, the inference + guide code

Results are written to results/memory_usage.csv.

Each build is incremental -- only the seven PAG objects and the link change --
so the whole sweep takes a couple of minutes, not a couple of hours.

Usage
-----
    python3 build_variants.py [--jobs 8] [--out ../results/memory_usage.csv]
    python3 build_variants.py --restore      # put pag_build.h back to -1
"""

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PAG_DIR = os.path.dirname(HERE)
FW_DIR = os.path.join(PAG_DIR, "firmware")
BUILD_H = os.path.join(FW_DIR, "pag_build.h")
ELF = os.path.join(FW_DIR, "build", "cf2.elf")
BIN = os.path.join(FW_DIR, "build", "cf2.bin")

sys.path.insert(0, PAG_DIR)
from pag_variants import VARIANTS  # noqa: E402

BUILD_H_TEMPLATE = """/**
 * pag_build.h - which controller(s) this image contains.
 *
 * Rewritten by tools/build_variants.py when measuring per-variant memory.
 * Keep the default at -1 (every variant, runtime switchable) so that a plain
 * `make` produces the image used for flying and for the in-situ timing.
 */
#ifndef PAG_BUILD_H
#define PAG_BUILD_H

#ifndef PAG_VARIANT
#define PAG_VARIANT (%s)
#endif

#endif /* PAG_BUILD_H */
"""


def write_build_h(variant):
    with open(BUILD_H, "w") as f:
        f.write(BUILD_H_TEMPLATE % variant)


def run_make(jobs):
    # oot.mk defaults OOT to $(PWD), which make reads from the *environment*
    # rather than from its working directory -- pass it explicitly.
    env = dict(os.environ)
    env["PWD"] = FW_DIR
    proc = subprocess.run(["make", "-j%d" % jobs, "OOT=%s" % FW_DIR],
                          cwd=FW_DIR, env=env,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    out = proc.stdout.decode("utf-8", "replace")
    if proc.returncode != 0:
        print(out[-4000:])
        raise SystemExit("[ERROR] build failed")
    return out


SIZE_RE = re.compile(
    r"Flash \|\s*(\d+)/\d+.*?text:\s*(\d+),\s*data:\s*(\d+).*?"
    r"RAM\s+\|\s*(\d+)/\d+.*?bss:\s*(\d+)",
    re.S)


def parse_build_summary(out):
    m = SIZE_RE.search(out)
    if not m:
        return None
    return {
        "flash": int(m.group(1)),
        "text": int(m.group(2)),
        "data": int(m.group(3)),
        "ram": int(m.group(4)),
        "bss": int(m.group(5)),
    }


def size_from_elf():
    out = subprocess.check_output(["arm-none-eabi-size", ELF]).decode()
    line = out.strip().splitlines()[-1].split()
    return {"text": int(line[0]), "data": int(line[1]), "bss": int(line[2])}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--out", default=os.path.join(PAG_DIR, "results", "memory_usage.csv"))
    ap.add_argument("--keep-bins", action="store_true",
                    help="copy each cf2.bin to results/firmware/")
    ap.add_argument("--restore", action="store_true",
                    help="only restore pag_build.h to the all-variants default")
    args = ap.parse_args()

    if args.restore:
        write_build_h("-1")
        print("pag_build.h restored to -1 (all variants)")
        return 0

    manifest_path = os.path.join(FW_DIR, "generated", "pag_models.json")
    with open(manifest_path) as f:
        manifest = {v["id"]: v for v in json.load(f)["variants"]}

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    bin_dir = os.path.join(os.path.dirname(args.out), "firmware")
    if args.keep_bins:
        os.makedirs(bin_dir, exist_ok=True)

    rows = []
    try:
        for variant in VARIANTS:
            print("building variant %d (%s) ..." % (variant.id, variant.tag))
            write_build_h(str(variant.id))
            out = run_make(args.jobs)

            summary = parse_build_summary(out) or {}
            elf = size_from_elf()
            weight_bytes = manifest.get(variant.id, {}).get("weight_bytes", 0)
            n_params = manifest.get(variant.id, {}).get("n_params", 0)
            arch = manifest.get(variant.id, {}).get("arch")

            rows.append({
                "id": variant.id,
                "tag": variant.tag,
                "label": variant.label,
                "arch": "" if not arch else "[%d,%d]" % tuple(arch),
                "n_params": n_params,
                "weight_bytes": weight_bytes,
                "text": elf["text"],
                "data": elf["data"],
                "bss": elf["bss"],
                "flash": summary.get("flash", elf["text"] + elf["data"]),
                "ram": summary.get("ram", elf["bss"] + elf["data"]),
            })
            print("    flash %d  ram %d" % (rows[-1]["flash"], rows[-1]["ram"]))

            if args.keep_bins and os.path.exists(BIN):
                shutil.copy(BIN, os.path.join(bin_dir, "cf2_%s.bin" % variant.tag))

        # Also build the runtime-switchable image, which is the one to flash.
        print("building the all-variants image ...")
        write_build_h("-1")
        out = run_make(args.jobs)
        summary = parse_build_summary(out) or {}
        elf = size_from_elf()
        all_row = {
            "id": -1, "tag": "all", "label": "All variants (flight image)",
            "arch": "", "n_params": sum(m.get("n_params", 0) for m in manifest.values()),
            "weight_bytes": sum(m.get("weight_bytes", 0) for m in manifest.values()),
            "text": elf["text"], "data": elf["data"], "bss": elf["bss"],
            "flash": summary.get("flash", elf["text"] + elf["data"]),
            "ram": summary.get("ram", elf["bss"] + elf["data"]),
        }
        if args.keep_bins and os.path.exists(BIN):
            shutil.copy(BIN, os.path.join(bin_dir, "cf2_all.bin"))
    finally:
        write_build_h("-1")

    baseline = next(r for r in rows if r["id"] == 0)
    for r in rows + [all_row]:
        r["d_flash"] = r["flash"] - baseline["flash"]
        r["d_ram"] = r["ram"] - baseline["ram"]
        r["code_bytes"] = r["d_flash"] - r["weight_bytes"]

    rows.append(all_row)
    fields = ["id", "tag", "label", "arch", "n_params", "weight_bytes",
              "code_bytes", "d_flash", "d_ram", "flash", "ram",
              "text", "data", "bss"]
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    print("\n%-12s %-9s %9s %9s %9s %9s %9s"
          % ("tag", "arch", "params", "weights", "code", "d_flash", "d_ram"))
    print("-" * 74)
    for r in rows:
        print("%-12s %-9s %9d %9d %9d %9d %9d"
              % (r["tag"], r["arch"], r["n_params"], r["weight_bytes"],
                 r["code_bytes"], r["d_flash"], r["d_ram"]))
    print("\nbaseline (variant 0) flash = %d B, ram = %d B" %
          (baseline["flash"], baseline["ram"]))
    print("wrote %s" % args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
