#ifndef STRATA_NECESSITY_H
#define STRATA_NECESSITY_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// The int128 implementation can safely bound 64 int64 debts with
// differences of int32 coefficients. Plans are immutable and reusable.
enum { ST_MAX_DEBTS=64, ST_MAX_CHOICES=64 };
typedef struct st_plan st_plan;
typedef struct { int64_t lo, hi; } st_interval;
typedef struct { uint64_t comparisons, refinements, exact_calls, terms; } st_stats;
// Refine return: 1 = strictly tighter sound interval, 0 = unavailable,
// negative = error. Resolve return: 0 = success, nonzero = error.
typedef int (*st_refine)(void *, size_t, st_interval *);
typedef int (*st_resolve)(void *, size_t, int64_t *);

st_plan *st_plan_create(size_t choices, size_t debts,
                        const int64_t *constants, const int32_t *coefficients);
void st_plan_destroy(st_plan *plan);

// Return the first minimum's index, or -1 on invalid input/callback failure.
// Bounds are trusted contracts. Callbacks must be deterministic and pure.
int st_choose(const st_plan *plan, const st_interval *bounds,
              st_refine refine, st_resolve resolve, void *context, st_stats *stats);

typedef struct { int64_t scale, bias; } st_affine;
// Return -1 on overflow, 0 otherwise. Macro is valid only for a
// computation whose intermediate arithmetic is unbounded, or whose
// intermediate int64 values are separately known to fit.
int st_fuse(const st_affine *ops, size_t count, st_affine *out);
int st_apply(st_affine op, int64_t input, int64_t *out);

#ifdef __cplusplus
}
#endif
#endif
