// Standalone reversible output-head experiment for Linux/AVX2.
// Canonical scores: sequential binary32 multiply/add, no contraction.
#include <float.h>
#include <fenv.h>
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifndef STRATA_GROUP
#define STRATA_GROUP 16
#endif
#if STRATA_GROUP != 16 && STRATA_GROUP != 32 && STRATA_GROUP != 64
#error "Unsupported residual group"
#endif
enum { GROUP = STRATA_GROUP, TILE = 32 };
typedef struct {
    int v, d, g;
    uint8_t *prefix, *base, *tail;
    size_t *offset;
    float *residual, *norm;
    size_t bytes;
} Head;

static void fail(const char *msg) {
    fprintf(stderr, "%s\n", msg);
    exit(1);
}
static void *alloc(size_t n) {
    void *p = malloc(n);
    if (!p) fail("Allocation failed");
    return p;
}
static uint32_t bits(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float value(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }
static void read_all(void *p, size_t n, FILE *f) {
    if (fread(p, 1, n, f) != n) fail("Truncated trace");
}
static double now(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t)) fail("Clock failure");
    return t.tv_sec + 1e-9*t.tv_nsec;
}
static float upward_norm(double sum) {
    // At most 2048 exact binary32 squares added in binary64.
    // 1e-12 dominates the relative summation and sqrt error.
    return nextafterf((float)(sqrt(sum) * (1.0 + 1e-12)), INFINITY);
}
static uint32_t coarse_bits(uint8_t p, uint8_t base) {
    if (((p >> 3) & 15) == 15) return 0;
    return ((uint32_t)(p & 128) << 24) |
           ((uint32_t)(base + ((p >> 3) & 15)) << 23) |
           ((uint32_t)(p & 7) << 20);
}
static Head encode(const float *w, int v, int d) {
    Head h = {.v=v, .d=d, .g=d/GROUP};
    size_t n = (size_t)v*d;
    h.prefix=alloc(n); h.base=alloc(v); h.tail=alloc(4*n);
    h.offset=alloc((v+1)*sizeof(size_t));
    h.residual=alloc((size_t)v*h.g*sizeof(float));
    h.norm=alloc(v*sizeof(float));
    size_t cursor=0;
    for (int i=0;i<v;i++) {
        const float *row=w+(size_t)i*d;
        int hist[256]={0}, best=1, count=-1, sum=0;
        for (int j=0;j<d;j++) {
            if (!isfinite(row[j])) fail("Nonfinite weights");
            hist[(bits(row[j])>>23)&255]++;
        }
        for (int e=1;e<=15;e++) sum+=hist[e];
        for (int e=1;e<=240;e++) {
            if (sum>count) {best=e; count=sum;}
            if(e<240) sum+=hist[e+15]-hist[e];
        }
        h.base[i]=best; h.offset[i]=cursor;
        uint64_t buffer=0; unsigned used=0;
        double wn=0, rn=0;
        for(int j=0;j<d;j++) {
            uint32_t u=bits(row[j]), e=(u>>23)&255;
            int ordinary=e>=(unsigned)best && e<(unsigned)best+15;
            uint8_t p=(u>>24)&128;
            p|=ordinary?((e-best)<<3)|((u>>20)&7):120;
            h.prefix[(size_t)(i/TILE)*TILE*d+TILE*j+i%TILE]=p;
            uint32_t t=ordinary?u&0xfffff:u;
            buffer|=(uint64_t)t<<used; used+=ordinary?20:32;
            while(used>=8) {h.tail[cursor++]=(uint8_t)buffer;buffer>>=8;used-=8;}
            double a=row[j], r=a-(double)value(coarse_bits(p,best));
            wn+=a*a; rn+=r*r;
            if((j+1)%GROUP==0) {
                h.residual[(size_t)i*h.g+j/GROUP]=upward_norm(rn); rn=0;
            }
        }
        if(used) h.tail[cursor++]=(uint8_t)buffer;
        h.norm[i]=upward_norm(wn);
    }
    h.offset[v]=cursor;
    uint8_t *tail=realloc(h.tail,cursor);
    if (!tail) fail("Tail resize failed");
    h.tail=tail;
    h.bytes=n+v+cursor+(v+1)*sizeof(size_t)+(size_t)v*(h.g+1)*sizeof(float);
    return h;
}
static void decode(const Head *h,int i,float *row) {
    const uint8_t *p=h->prefix+(size_t)(i/TILE)*TILE*h->d+i%TILE;
    size_t cursor=h->offset[i];
    uint64_t buffer=0; unsigned used=0;
    for(int j=0;j<h->d;j++) {
        int escape=((p[TILE*j]>>3)&15)==15;
        unsigned width=escape?32:20;
        while(used<width) {buffer|=(uint64_t)h->tail[cursor++]<<used;used+=8;}
        uint32_t t=(uint32_t)buffer;
        if(!escape) t=(t&0xfffff)|coarse_bits(p[TILE*j],h->base[i]);
        row[j]=value(t);
        buffer>>=width; used-=width;
    }
    if(cursor!=h->offset[i+1]) fail("Tail decoding failed");
}
static float exact_dot(const float *w,const float *x,int d) {
    float s=0;
    for(int j=0;j<d;j++) s+=w[j]*x[j];
    return s;
}
static void prefix_dot_tile(const Head *h,int i,const float *x,float *scores) {
    const uint8_t *p=h->prefix+(size_t)i*h->d;
    __m256 accum[4]={0};
    __m256i base[4];
    for(int k=0;k<4;k++) base[k]=_mm256_slli_epi32(_mm256_cvtepu8_epi32(
        _mm_loadl_epi64((const __m128i_u *)(h->base+i+8*k))),23);
    const __m256i mag=_mm256_set1_epi32(127), sign=_mm256_set1_epi32(128);
    const __m256i escape=_mm256_set1_epi32(120);
    for(int j=0;j<h->d;j++) {
        __m256 query=_mm256_set1_ps(x[j]);
        for(int k=0;k<4;k++) {
            __m256i b=_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i_u *)(p+TILE*j+8*k)));
            __m256i u=_mm256_add_epi32(_mm256_slli_epi32(_mm256_and_si256(b,mag),20),base[k]);
            u=_mm256_or_si256(u,_mm256_slli_epi32(_mm256_and_si256(b,sign),24));
            u=_mm256_andnot_si256(_mm256_cmpeq_epi32(_mm256_and_si256(b,escape),escape),u);
            accum[k]=_mm256_add_ps(accum[k],_mm256_mul_ps(_mm256_castsi256_ps(u),query));
        }
    }
    for(int k=0;k<4;k++) _mm256_storeu_ps(scores+8*k,accum[k]);
}
static double residual_bound(const float *w,const float *q,int groups) {
    __m256d accum=_mm256_setzero_pd();
    int g=0;
    for(;g+4<=groups;g+=4) {
        __m256d a=_mm256_cvtps_pd(_mm_loadu_ps(w+g));
        __m256d b=_mm256_cvtps_pd(_mm_loadu_ps(q+g));
        accum=_mm256_add_pd(accum,_mm256_mul_pd(a,b));
    }
    double lane[4]; _mm256_storeu_pd(lane,accum);
    double sum=lane[0]+lane[1]+lane[2]+lane[3];
    for(;g<groups;g++) sum+=(double)w[g]*q[g];
    return sum;
}
static int select_head(const Head *h,const float *x,float *row,double *upper,
                       const float *ref,size_t *rows,size_t *reads) {
    float q[128]; double total=0;
    for(int g=0;g<h->g;g++) {
        double s=0;
        for(int j=0;j<GROUP;j++) {double a=x[g*GROUP+j];if(!isfinite(a)) fail("Nonfinite query");s+=a*a;}
        total+=s; q[g]=upward_norm(s);
    }
    double xn=upward_norm(total);
    int seed=0; float peak=-INFINITY;
    float scores[TILE];
    for(int i=0;i<h->v;i++) {
        if(i%TILE==0) prefix_dot_tile(h,i,x,scores);
        // Canonical FP32 and prefix SIMD accumulation both have fewer
        // than 2*d+8 rounded operations per path. 8*d*eps bounds
        // their combined absolute error for d<=2048 (incl. subnormals).
        double magnitude=(double)h->norm[i]*xn;
        if(!(magnitude<FLT_MAX/4.0)) fail("Unsupported score magnitude");
        float a=scores[i%TILE];
        double e=residual_bound(h->residual+(size_t)i*h->g,q,h->g);
        e=e*(1.0+1e-12) + 8.0*h->d*FLT_EPSILON*magnitude + 8.0*h->d*FLT_MIN;
        upper[i]=nextafter((double)a+e,INFINITY);
        if(ref && !(nextafter((double)a-e,-INFINITY)<=ref[i] && ref[i]<=upper[i]))
            fail("Bound violation");
        if(a>peak) {peak=a;seed=i;}
    }
    decode(h,seed,row);
    float best=exact_dot(row,x,h->d); int winner=seed;
    *rows=1;
    *reads=h->bytes-h->offset[h->v]+h->offset[seed+1]-h->offset[seed];
    for(int i=0;i<h->v;i++) {
        if(i==seed || upper[i]<best || (upper[i]==best && i>winner)) continue;
        decode(h,i,row); float y=exact_dot(row,x,h->d);
        *rows+=1; *reads+=h->offset[i+1]-h->offset[i];
        if(y>best || (y==best && i<winner)) {best=y;winner=i;}
    }
    return winner;
}
static int packed_dense(const float *w,const float *x,int v,int d,float *out) {
    for(int i=0;i<v;i+=TILE) {
        __m256 a[4]={0};
        const float *p=w+(size_t)i*d;
        for(int j=0;j<d;j++,p+=TILE) {
            __m256 q=_mm256_set1_ps(x[j]);
            for(int k=0;k<4;k++) a[k]=_mm256_add_ps(a[k],_mm256_mul_ps(q,_mm256_loadu_ps(p+8*k)));
        }
        for(int k=0;k<4;k++) _mm256_storeu_ps(out+i+8*k,a[k]);
    }
    int winner=0;
    for(int i=1;i<v;i++) if(out[i]>out[winner]) winner=i;
    return winner;
}
static void self_test(void) {
    enum { V=32,D=64 };
    float w[V*D],x[D],row[D],ref[V];
    double upper[V];
    uint32_t rng=12345;
    for(int i=0;i<V*D;i++) {
        rng=rng*1664525u+1013904223u;
        uint32_t u=(rng&0x807fffffu)|((uint32_t)(100+(rng>>24)%40)<<23);
        w[i]=value(u);
    }
    w[0]=value(0x80000000u); w[1]=value(1u);
    w[2]=value(0x807fffffu); w[3]=0.0f;
    memcpy(w+D,w,D*4);
    Head h=encode(w,V,D);
    for(int i=0;i<V;i++) {
        decode(&h,i,row);
        if(memcmp(row,w+i*D,D*4)) fail("Self-test round trip");
    }
    for(int trial=0;trial<128;trial++) {
        for(int j=0;j<D;j++) {
            rng=rng*1664525u+1013904223u;
            x[j]=trial==0?0.0f:(float)(int32_t)rng/2147483648.0f;
        }
        int expected=0;
        for(int i=0;i<V;i++) {
            ref[i]=exact_dot(w+i*D,x,D);
            if(ref[i]>ref[expected]) expected=i;
        }
        size_t rows,reads;
        int actual=select_head(&h,x,row,upper,ref,&rows,&reads);
        if(actual!=expected) fail("Self-test winner mismatch");
    }
    free(h.prefix);free(h.base);free(h.tail);free(h.offset);free(h.residual);free(h.norm);
    puts("Native self-test: 128 decisions, 4096 intervals, zero mismatches");
}
int main(int argc,char **argv) {
    if(fegetround()!=FE_TONEAREST || (_mm_getcsr() & ((1u<<15)|(1u<<6))))
        fail("Requires nearest rounding and gradual underflow");
    if(argc==2 && !strcmp(argv[1],"--self-test")) {self_test();return 0;}
    if(argc!=2) fail("Usage: packed TRACE | --self-test");
    FILE *f=fopen(argv[1],"rb"); if(!f) fail("Cannot open trace");
    int32_t d,v;read_all(&d,4,f);read_all(&v,4,f);
    if(d<GROUP||d>2048||d%GROUP||v<TILE||v>256000||v%TILE) fail("Unsupported shape");
    size_t n=(size_t)d*v;
    float *w=alloc(n*4),*row=alloc(d*4),*x=alloc(d*4),*ref=alloc(v*4),*out=alloc(v*4);
    double *upper=alloc(v*sizeof(double));
    read_all(w,n*4,f); Head h=encode(w,v,d);
    for(int i=0;i<v;i++) {decode(&h,i,row);if(memcmp(row,w+(size_t)i*d,d*4)) fail("Round trip mismatch");}
    float *packed=alloc(n*4);
    for(int i=0;i<v;i+=TILE) for(int j=0;j<d;j++) for(int k=0;k<TILE;k++)
        packed[(size_t)i*d+j*TILE+k]=w[(size_t)(i+k)*d+j];
    free(w);
    size_t decisions=0,rows_total=0,reads_total=0,maxrows=0;
    double dense_time=0,head_time=0;
    int32_t meta[3];
    for(;;) {
        size_t got=fread(meta,1,sizeof(meta),f);
        if(!got) {if(ferror(f)) fail("Read error");break;}
        if(got!=sizeof(meta)) fail("Truncated metadata");
        read_all(x,d*4,f);read_all(ref,v*4,f);
        for(int i=0;i<v;i++) if(!isfinite(ref[i])) fail("Nonfinite reference");
        size_t rows,reads;
        int a=packed_dense(packed,x,v,d,out);
        if(a!=meta[2]||memcmp(ref,out,v*4)) fail("Dense reference mismatch");
        int b=select_head(&h,x,row,upper,ref,&rows,&reads);
        if(a!=b) fail("Packed winner mismatch");
        rows_total+=rows; reads_total+=reads; if(rows>maxrows) maxrows=rows;
        // Audit outside timing. Alternate order, three repeats.
        for(int r=0;r<3;r++) {
            if((r+decisions)%2==0) {
                double t=now();a=packed_dense(packed,x,v,d,out);dense_time+=now()-t;
                t=now();b=select_head(&h,x,row,upper,NULL,&rows,&reads);head_time+=now()-t;
            } else {
                double t=now();b=select_head(&h,x,row,upper,NULL,&rows,&reads);head_time+=now()-t;
                t=now();a=packed_dense(packed,x,v,d,out);dense_time+=now()-t;
            }
            if(a!=b || a!=meta[2]) fail("Timed winner mismatch");
        }
        decisions++;
    }
    if(!decisions) fail("Empty trace");
    printf("Residual group: %d\n",GROUP);
    printf("Bitwise weights: %zu; decisions: %zu; interval checks: %zu; mismatches: 0\n",n,decisions,decisions*v);
    printf("Packed storage: %zu bytes (%.3f x FP32); mean logical payload %.3f x FP32\n",h.bytes,(double)h.bytes/(n*4),(double)reads_total/(decisions*n*4));
    printf("Exact rows: mean %.2f; maximum %zu\n",(double)rows_total/decisions,maxrows);
    printf("Packed FP32 %.2f us; reversible %.2f us; speedup %.3fx\n",dense_time*1e6/(3*decisions),head_time*1e6/(3*decisions),dense_time/head_time);
    free(h.prefix);free(h.base);free(h.tail);free(h.offset);free(h.residual);free(h.norm);
    free(row);free(x);free(ref);free(out);free(upper);free(packed);fclose(f);
    return 0;
}
