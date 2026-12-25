#include "necessity.h"

#include <limits.h>
#include <stdlib.h>
#include <string.h>

typedef __int128 wide;
typedef struct { uint8_t debt; int64_t coefficient; } term;
typedef struct { size_t offset, count; wide constant; } pair;
struct st_plan {
    size_t choices, debts;
    pair *pairs;
    term *terms;
};

st_plan *st_plan_create(size_t choices, size_t debts,
                        const int64_t *constants, const int32_t *coefficients) {
    if (!choices || choices > ST_MAX_CHOICES || debts > ST_MAX_DEBTS ||
        !constants || (debts && !coefficients)) return NULL;
    st_plan *p=calloc(1,sizeof(*p));
    if (!p) return NULL;
    p->choices=choices; p->debts=debts;
    p->pairs=calloc(choices*choices,sizeof(*p->pairs));
    // At most C(C-1)/2 pairs, each containing up to D nonzero terms.
    size_t cap=choices*(choices-1)/2*debts;
    p->terms=malloc((cap?cap:1)*sizeof(*p->terms));
    if(!p->pairs || !p->terms) {st_plan_destroy(p);return NULL;}
    size_t n=0;
    for(size_t i=1;i<choices;i++) for(size_t j=0;j<i;j++) {
        pair *q=&p->pairs[i*choices+j];
        q->offset=n;
        q->constant=(wide)constants[i]-constants[j];
        for(size_t k=0;k<debts;k++) {
            int64_t a=(int64_t)coefficients[i*debts+k]-coefficients[j*debts+k];
            if (a) p->terms[n++]=(term){(uint8_t)k,a};
        }
        q->count=n-q->offset;
    }
    return p;
}

void st_plan_destroy(st_plan *p) {
    if(p){free(p->pairs);free(p->terms);free(p);}
}

static inline void contribution(term t, st_interval b, wide *lo, wide *hi) {
    wide a=(wide)t.coefficient*b.lo, z=(wide)t.coefficient*b.hi;
    if(a<=z){*lo=a;*hi=z;}else{*lo=z;*hi=a;}
}

int st_choose(const st_plan *p, const st_interval *bounds,
              st_refine refine, st_resolve resolve, void *context, st_stats *stats) {
    if(!p || (p->debts && !bounds) || !resolve || !stats) return -1;
    st_interval state[ST_MAX_DEBTS];
    memset(stats,0,sizeof(*stats));
    if(p->debts) memcpy(state,bounds,p->debts*sizeof(*state));
    for(size_t i=0;i<p->debts;i++) if(state[i].lo>state[i].hi) return -1;
    size_t winner=0;
    for(size_t i=1;i<p->choices;i++) {
        const pair *q=&p->pairs[i*p->choices+winner];
        const term *ts=p->terms+q->offset;
        wide lo=q->constant, hi=q->constant;
        ++stats->comparisons;
        stats->terms+=q->count;
        // Compile-time cancellation is already reflected in ts.
        for(size_t j=0;j<q->count;j++) {
            wide a,b;contribution(ts[j],state[ts[j].debt],&a,&b);
            lo+=a;hi+=b;
        }
        while(lo<0 && hi>=0) {
            size_t pick=0;
            wide largest=0;
            for(size_t j=0;j<q->count;j++) {
                wide a,b;contribution(ts[j],state[ts[j].debt],&a,&b);
                if(b-a>largest){largest=b-a;pick=j;}
            }
            if(!largest) return -1;
            term t=ts[pick];size_t k=t.debt;
            st_interval old=state[k], next=old;
            int refined=refine?refine(context,k,&next):0;
            if(refined<0 || refined>1) return -1;
            if(refined) {
                if(next.lo<old.lo||next.hi>old.hi||next.lo>next.hi||
                   (next.lo==old.lo&&next.hi==old.hi)) return -1;
                ++stats->refinements;
            } else {
                int64_t value;
                if(resolve(context,k,&value)||value<old.lo||value>old.hi) return -1;
                next=(st_interval){value,value};
                ++stats->exact_calls;
            }
            wide a,b,c,d;
            contribution(t,old,&a,&b);contribution(t,next,&c,&d);
            lo+=c-a; hi+=d-b;
            state[k]=next;
        }
        if(hi<0) winner=i;
    }
    return (int)winner;
}

static int narrow(wide x,int64_t *out) {
    if(x<INT64_MIN || x>INT64_MAX) return -1;
    *out=(int64_t)x;return 0;
}
int st_fuse(const st_affine *ops,size_t count,st_affine *out) {
    if(!out || (count&&!ops)) return -1;
    st_affine m={1,0};
    for(size_t i=0;i<count;i++) {
        if(narrow((wide)ops[i].scale*m.scale,&m.scale)||
           narrow((wide)ops[i].scale*m.bias+ops[i].bias,&m.bias)) return -1;
    }
    *out=m;return 0;
}
int st_apply(st_affine op,int64_t input,int64_t *out) {
    if(!out) return -1;
    return narrow((wide)op.scale*input+op.bias,out);
}
