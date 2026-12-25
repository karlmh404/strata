// A controlled benchmark with matched eager and compiled baselines.
// No language model or tokenizer is involved.
#include "necessity.h"
#include <inttypes.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { N=20000, ROUNDS=7, OPS=32 };
typedef __int128 wide;
typedef struct { uint64_t seed[3]; int64_t value[3]; st_affine macro;
                 unsigned cost; unsigned prefix; } task;
static uint64_t rng=42;
static uint64_t next(void) {
    rng^=rng<<13;rng^=rng>>7;rng^=rng<<17;return rng;
}
static void check(int ok,const char *msg) {
    if(!ok){fprintf(stderr,"%s\n",msg);exit(1);}
}
static double now(void) {
    struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);
    return t.tv_sec+1e-9*t.tv_nsec;
}
static int64_t expensive(uint64_t seed,unsigned cost) {
    for(unsigned i=0;i<cost;i++){seed^=seed<<13;seed^=seed>>7;seed^=seed<<17;}
    return (int64_t)(seed&1023);
}
static int resolve(void *ctx,size_t k,int64_t *out) {
    task *t=ctx;
    int64_t raw=t->cost?expensive(t->seed[k],t->cost):t->value[k];
    return st_apply(t->macro,raw,out);
}
static int refine(void *ctx,size_t k,st_interval *b) {
    task *t=ctx;
    if(!t->prefix || t->cost || b->hi-b->lo<256) return 0;
    int64_t true_value=t->value[k]+t->macro.bias;
    int64_t mid=b->lo+(b->hi-b->lo)/2;
    if(true_value<=mid)b->hi=mid;else b->lo=mid+1;
    return 1;
}
static int eager(task *t,const int32_t *coeff,const int64_t *constant,
                 int fused,const st_affine *ops) {
    int64_t values[3];
    for(int k=0;k<3;k++){
        if(fused) check(!resolve(t,k,&values[k]),"Eager fusion overflow");
        else {
            values[k]=t->cost?expensive(t->seed[k],t->cost):t->value[k];
            for(int j=0;j<OPS;j++)
                check(!st_apply(ops[j],values[k],&values[k]),"Eager overflow");
        }
    }
    wide best=0;int winner=0;
    for(int i=0;i<3;i++){
        wide score=constant[i];
        for(int k=0;k<3;k++)score+=(wide)coeff[i*3+k]*values[k];
        if(!i||score<best){best=score;winner=i;}
    }
    return winner;
}
static int adapt(const st_plan *plan,task *t,st_stats *stats) {
    st_interval bounds[3];
    for(int i=0;i<3;i++)bounds[i]=(st_interval){t->macro.bias,t->macro.bias+1023};
    return st_choose(plan,bounds,refine,resolve,t,stats);
}
static int cmp_double(const void *a,const void *b) {
    double x=*(const double *)a,y=*(const double *)b;
    return (x>y)-(x<y);
}
static void experiment(const char *label,unsigned cost,int prefix,int shared) {
    const int64_t constants[3]={0,0,512};
    int32_t coeff[9]={1,1,0,1,0,1,1,0,0};
    if(!shared){const int32_t other[9]={1,0,0,0,1,0,0,0,1};
        memcpy(coeff,other,sizeof(coeff));}
    st_affine ops[OPS],macro;
    for(int j=0;j<OPS;j++)ops[j]=(st_affine){1,(int64_t)(next()%21)-10};
    check(!st_fuse(ops,OPS,&macro),"Fusion overflow");
    st_plan *plan=st_plan_create(3,3,constants,coeff);
    check(plan!=NULL,"Plan allocation");
    task *tasks=calloc(N,sizeof(*tasks));
    int *answers=malloc(N*sizeof(*answers));
    check(tasks&&answers,"Task allocation");
    st_stats total={0};
    for(int i=0;i<N;i++){
        task *t=&tasks[i];
        t->macro=macro;t->cost=cost;t->prefix=prefix;
        for(int k=0;k<3;k++){t->seed[k]=next();t->value[k]=next()&1023;}
        answers[i]=eager(t,coeff,constants,0,ops);
        check(eager(t,coeff,constants,1,ops)==answers[i],"Fused baseline mismatch");
        st_stats s;check(adapt(plan,t,&s)==answers[i],"Adaptive mismatch");
        total.exact_calls+=s.exact_calls;total.refinements+=s.refinements;
        total.terms+=s.terms;
    }
    double timing[3][ROUNDS];
    for(int r=0;r<ROUNDS;r++)for(int k=0;k<3;k++){
        int method=(r+k)%3;
        uint64_t checksum=0;double start=now();
        for(int i=0;i<N;i++){
            int result;
            if(method==2){st_stats s;result=adapt(plan,&tasks[i],&s);}
            else result=eager(&tasks[i],coeff,constants,method,ops);
            check(result==answers[i],"Timed mismatch");
            checksum+=(unsigned)result;
        }
        timing[method][r]=(now()-start)*1e9/N;
        check(checksum<=2*N,"Invalid checksum");
    }
    for(int i=0;i<3;i++)qsort(timing[i],ROUNDS,sizeof(double),cmp_double);
    double a=timing[0][ROUNDS/2],b=timing[1][ROUNDS/2],c=timing[2][ROUNDS/2];
    printf("%-23s %9.1f %9.1f %9.1f %7.3fx %8.3f %8.3f\n",label,a,b,c,b/c,
           (double)total.exact_calls/N,(double)total.refinements/N);
    st_plan_destroy(plan);free(tasks);free(answers);
}
static int resolve_table(void *ctx,size_t k,int64_t *out) {
    *out=((int64_t *)ctx)[k];return 0;
}
static int bad_refine(void *ctx,size_t k,st_interval *bound) {
    (void)ctx;(void)k;(void)bound;return 1;
}
static int reject_resolve(void *ctx,size_t k,int64_t *out) {
    (void)ctx;(void)k;(void)out;return -1;
}
static void self_test(void) {
    for(int i=0;i<4000;i++){
        enum { C=5,D=8 };
        int64_t constants[C],values[D];int32_t coeff[C*D];st_interval bounds[D];
        for(int k=0;k<D;k++){
            values[k]=(int64_t)(next()%1000)-500;
            bounds[k]=(st_interval){values[k]-100,values[k]+100};
        }
        if(i%20==0){values[0]=INT64_MAX;bounds[0]=(st_interval){INT64_MAX-100,INT64_MAX};}
        if(i%20==1){values[0]=INT64_MIN;bounds[0]=(st_interval){INT64_MIN,INT64_MIN+100};}
        int winner=0;wide best=0;
        for(int j=0;j<C;j++){
            constants[j]=(int64_t)(next()%1000)-500;wide score=constants[j];
            for(int k=0;k<D;k++){
                coeff[j*D+k]=i%20<2?(k%2?INT32_MIN:INT32_MAX):(int32_t)(next()%21)-10;
                score+=(wide)coeff[j*D+k]*values[k];
            }
            if(!j||score<best){best=score;winner=j;}
        }
        st_plan *p=st_plan_create(C,D,constants,coeff);st_stats stats;
        check(p&&st_choose(p,bounds,NULL,resolve_table,values,&stats)==winner,"Random self-test mismatch");
        st_plan_destroy(p);
    }
    st_affine ops[2]={{INT64_MAX,0},{2,0}},m;
    check(st_fuse(ops,2,&m)==-1,"Fusion overflow accepted");
    int64_t out;check(st_apply((st_affine){INT64_MAX,1},2,&out)==-1,"Apply overflow accepted");
    const int64_t c[]={0,0};const int32_t coeff[]={1,1};st_interval b={-10,10};
    st_plan *p=st_plan_create(2,1,c,coeff);st_stats stats;
    check(p&&st_choose(p,&b,NULL,reject_resolve,NULL,&stats)==0,"Cancellation/tie failed");
    st_plan_destroy(p);
    const int32_t other[]={0,1};p=st_plan_create(2,1,c,other);
    check(p&&st_choose(p,&b,bad_refine,reject_resolve,NULL,&stats)==-1,"Bad refinement accepted");
    check(st_choose(p,&b,NULL,reject_resolve,NULL,&stats)==-1,"Resolver failure ignored");
    st_plan_destroy(p);
    puts("Native decision self-test: 4000 randomized cases, extremes, ties and callback errors passed");
}
int main(int argc,char **argv) {
    self_test();
    if(argc==2&&!strcmp(argv[1],"--self-test")) return 0;
    puts("Median ns/decision, 20,000 decisions x 7 rounds; zero mismatches");
    puts("Workload                  sequential     fused  adaptive   vs fused    exact   refine");
    experiment("Cheap / prefix",0,1,1);
    experiment("Cheap / no sharing",0,0,0);
    experiment("Expensive / 64",64,0,1);
    experiment("Expensive / 512",512,0,1);
    experiment("Expensive / 512 no share",512,0,0);
    puts("Fused baseline precompiles the same affine macro; adaptive plans are precompiled.");
    puts("Synthetic workloads only; no LLM token count or model latency measured.");
    return 0;
}
