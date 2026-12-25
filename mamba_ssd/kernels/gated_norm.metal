kernel void forward_pre(device const float* x [[buffer(0)]],
    device const float* gate [[buffer(1)]],device float* value [[buffer(2)]],
    device float* square [[buffer(3)]],uint idx [[thread_position_in_grid]]) {
    if(idx>=TOTAL) return;
    float v=x[idx]*gate[idx];
    value[idx]=v;square[idx]=v*v;
}
kernel void forward_post(device const float* value [[buffer(0)]],
    device const float* statistic [[buffer(1)]],device const float* weight [[buffer(2)]],
    device float* output [[buffer(3)]],uint idx [[thread_position_in_grid]]) {
    uint lane=idx%32,gid=idx/32;
    float r=0.0f;
    if(lane==0) r=statistic[gid];
    r=simd_broadcast(r,0);
    for(uint c=lane;c<GROUP;c+=32) {
        uint offset=gid*GROUP+c;
        float normalized=value[offset]*r;
        output[offset]=normalized*weight[offset%WIDTH];
    }
}

struct Pair { float hi; float lo; };
inline Pair number(float x) { return {x,0.0f}; }
inline Pair plusp(Pair a,Pair b) {
    float s=a.hi+b.hi,v=s-a.hi;
    float e=(a.hi-(s-v))+(b.hi-v);
    e+=a.lo+b.lo;
    float hi=s+e;
    return {hi,e-(hi-s)};
}
inline Pair negp(Pair a) { return {-a.hi,-a.lo}; }
inline Pair minusp(Pair a,Pair b) { return plusp(a,negp(b)); }
inline Pair timesp(Pair a,Pair b) {
    float p=a.hi*b.hi;
    float e=fma(a.hi,b.hi,-p)+a.hi*b.lo+a.lo*b.hi+a.lo*b.lo;
    float hi=p+e;
    return {hi,e-(hi-p)};
}
inline Pair dividep(Pair a,Pair b) {
    float q=a.hi/b.hi;
    Pair rem=minusp(a,timesp(b,number(q)));
    return plusp(number(q),number((rem.hi+rem.lo)/b.hi));
}
inline Pair invroot(Pair a) {
    Pair r=number(rsqrt(a.hi));
    Pair residual=minusp(number(1.0f),timesp(a,timesp(r,r)));
    return plusp(r,timesp(timesp(number(0.5f),r),residual));
}
inline Pair sigmoidp(float z) {
    float e=exp(z<0.0f ? z : -z);
    Pair d=plusp(number(1.0f),number(e));
    return dividep(number(z<0.0f ? e : 1.0f),d);
}
inline Pair silup(float z) { return timesp(number(z),sigmoidp(z)); }
inline Pair shfl(Pair a,uint shift) {
    return {simd_shuffle_down(a.hi,shift),simd_shuffle_down(a.lo,shift)};
}
inline Pair broadcastp(Pair a) {
    return {simd_broadcast(a.hi,0),simd_broadcast(a.lo,0)};
}
kernel void norm_vjp(device const float* x [[buffer(0)]],
    device const float* z [[buffer(1)]],device const float* w [[buffer(2)]],
    device const float* incoming [[buffer(3)]],device float* dx [[buffer(4)]],
    device float* dz [[buffer(5)]],device float* stats [[buffer(6)]],
    uint3 pos [[thread_position_in_grid]]) {
    uint lane=pos.x%32,gid=pos.x/32,row=gid/GROUPS;
    uint channel0=(gid%GROUPS)*GROUP,base=row*WIDTH+channel0;
    Pair squares=number(0.0f),dot=number(0.0f);
    for(uint c=lane;c<GROUP;c+=32) {
        uint idx=base+c;
        Pair v=timesp(number(x[idx]),silup(z[idx]));
        Pair q=timesp(number(incoming[idx]),number(w[channel0+c]));
        squares=plusp(squares,timesp(v,v));
        dot=plusp(dot,timesp(v,q));
    }
    for(uint shift=16;shift>0;shift/=2) {
        Pair a=shfl(squares,shift),b=shfl(dot,shift);
        if(lane+shift<32) { squares=plusp(squares,a);dot=plusp(dot,b); }
    }
    squares=dividep(broadcastp(squares),number(float(GROUP)));
    dot=dividep(broadcastp(dot),number(float(GROUP)));
    Pair denom=plusp(squares,number(EPS)),r=invroot(denom);
    Pair r3=timesp(r,timesp(r,r));
    if(lane==0) { stats[gid*2]=r.hi;stats[gid*2+1]=r.lo; }
    for(uint c=lane;c<GROUP;c+=32) {
        uint idx=base+c;
        Pair sig=sigmoidp(z[idx]),gate=timesp(number(z[idx]),sig);
        Pair v=timesp(number(x[idx]),gate);
        Pair q=timesp(number(incoming[idx]),number(w[channel0+c]));
        Pair dv=timesp(minusp(timesp(q,denom),timesp(v,dot)),r3);
        Pair gx=timesp(dv,gate);
        Pair derivative=timesp(sig,plusp(number(1.0f),timesp(number(z[idx]),minusp(number(1.0f),sig))));
        Pair gz=timesp(timesp(dv,number(x[idx])),derivative);
        dx[idx]=gx.hi+gx.lo;dz[idx]=gz.hi+gz.lo;
    }
}
kernel void weight_vjp(device const float* x [[buffer(0)]],
    device const float* z [[buffer(1)]],device const float* incoming [[buffer(2)]],
    device const float* stats [[buffer(3)]],device float* dw [[buffer(4)]],
    uint3 pos [[thread_position_in_grid]]) {
    uint c=pos.x;
    if(c>=WIDTH) return;
    Pair sum=number(0.0f);
    for(uint row=0;row<ROWS;++row) {
        uint idx=row*WIDTH+c,s=(row*GROUPS+c/GROUP)*2;
        Pair r={stats[s],stats[s+1]};
        Pair v=timesp(number(x[idx]),silup(z[idx]));
        sum=plusp(sum,timesp(number(incoming[idx]),timesp(v,r)));
    }
    dw[c]=sum.hi+sum.lo;
}
