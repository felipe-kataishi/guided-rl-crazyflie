/**
 * pag_build.h - which controller(s) this image contains.
 *
 * Rewritten by tools/build_variants.py when measuring per-variant memory.
 * Keep the default at -1 (every variant, runtime switchable) so that a plain
 * `make` produces the image used for flying and for the in-situ timing.
 */
#ifndef PAG_BUILD_H
#define PAG_BUILD_H

#ifndef PAG_VARIANT
#define PAG_VARIANT (-1)
#endif

#endif /* PAG_BUILD_H */
