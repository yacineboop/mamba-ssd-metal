const uint lane=thread_position_in_grid.x, row=thread_position_in_grid.z;
const uint NC=K-1;
if (row>=BS*NC*H) return;
uint b=row/(NC*H), c=(row/H)%NC, h=row%H;
threadgroup float increments[Q];
for (uint i=lane; i<Q; i+=32) {
    uint t=c*Q+i;
    float d=0.0f;
    if (t<T) {
        uint di=(b*T+t)*H+h;
        float raw=float(Dt[di])+(HAS_BIAS ? Bias[h] : 0.0f);
        d=ssd_clamp(SOFTPLUS ? ssd_softplus(raw) : raw,Limits[0],Limits[1]);
        Delta[di]=d;
    }
    increments[i]=ssd_mul(d,A[h]);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (lane==0) {
    float total=0.0f, error=0.0f;
    for (uint i=0; i<Q; ++i) {
        uint t=c*Q+i;
        if (HAS_SEQ && i>0 && t<T && Seq[b*T+t]!=Seq[b*T+t-1]) {
            total=0.0f;
            error=0.0f;
        }
        float adjusted=increments[i]-error, next=total+adjusted;
        error=isfinite(next) ? (next-total)-adjusted : 0.0f; total=next;
        Prefix[row*Q+i]=total;
        Prefix[BS*NC*H*Q+row*Q+i]=error;
    }
}
