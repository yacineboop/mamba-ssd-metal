const uint lane = thread_position_in_grid.x, p = thread_position_in_grid.y;
const uint owner = thread_position_in_grid.z;
const uint CHUNKS=CHUNK_PARALLEL ? K-1 : 1;
const uint bh=owner/CHUNKS, owned_chunk=owner%CHUNKS;
if (p >= P || bh >= BS * H) return;
const uint b = bh / H, h = bh % H, g = h / (H / G);
float adj[R], path[Q + 1][R];
float a_total=0.0f, a_error=0.0f, d_total=0.0f, d_error=0.0f;
float bias_total=0.0f, bias_error=0.0f;
for (uint r=0; r<R; ++r) {
    uint n=lane+32*r;
    adj[r]=n<N ? DS[(bh*P+p)*N+n] : 0.0f;
}
const int last_chunk=CHUNK_PARALLEL ? int(owned_chunk) : int(K)-2;
const int first_chunk=CHUNK_PARALLEL ? last_chunk : 0;
for (int ck=last_chunk; ck>=first_chunk; --ck) {
    const uint start=uint(ck)*Q, count=min(Q,T-start);
    if (REVERSE_CHECKPOINTS) {
        const uint NC=K-1;
        for (uint r=0;r<R;++r) {
            uint n=lane+32*r;
            adj[r]=n<N ? AdjCheckpoints[((b*NC+uint(ck))*H*P+h*P+p)*N+n] : 0.0f;
        }
    }
    for (uint r=0; r<R; ++r) {
        uint n=lane+32*r;
        path[0][r]=n<N ? Checkpoints[((b*K+ck)*H*P+h*P+p)*N+n] : 0.0f;
    }
    for (uint i=0; i<count; ++i) {
        const uint t=start+i, xi=((b*T+t)*H+h)*P+p;
        bool reset=HAS_SEQ && Seq[b*T+t]!=(t>0 ? Seq[b*T+t-1] : 0);
        float raw=Dt[(b*T+t)*H+h]+(HAS_BIAS ? Bias[h] : 0.0f);
        float delta=ssd_clamp(SOFTPLUS ? ssd_softplus(raw) : raw,Limits[0],Limits[1]);
        float alpha=exp(ssd_mul(delta,A[h]));
        for (uint r=0; r<R; ++r) {
            uint n=lane+32*r;
            path[i+1][r]=n<N ? (reset ? 0.0f : alpha*path[i][r])
                +ssd_mul(delta,X[xi])*B[((b*T+t)*G+g)*N+n] : 0.0f;
        }
    }
    for (int i=int(count)-1; i>=0; --i) {
        uint t=start+uint(i), xi=((b*T+t)*H+h)*P+p, di=(b*T+t)*H+h;
        bool reset=HAS_SEQ && Seq[b*T+t]!=(t>0 ? Seq[b*T+t-1] : 0);
        float raw=Dt[di]+(HAS_BIAS ? Bias[h] : 0.0f);
        float unbounded=SOFTPLUS ? ssd_softplus(raw) : raw;
        float delta=ssd_clamp(unbounded,Limits[0],Limits[1]), alpha=exp(ssd_mul(delta,A[h]));
        float xv=X[xi], dy=DY[xi], zv=HAS_Z ? Z[xi] : 0.0f;
        float sig=1.0f/(1.0f+exp(-zv));
        float effective_dy=HAS_Z ? dy*zv*sig : dy;
        float dx=0.0f, ddelta=0.0f, da=0.0f, pre_y=0.0f;
        for (uint r=0; r<R; ++r) {
            uint n=lane+32*r;
            if (n<N) {
                uint bc=((b*T+t)*G+g)*N+n;
                float bv=B[bc], cv=C[bc], prev=reset ? 0.0f : path[i][r];
                pre_y+=path[i+1][r]*cv;
                adj[r]+=effective_dy*cv;
                float drive=adj[r]*bv, decay=(adj[r]*prev)*alpha;
                dx+=drive;
                ddelta+=decay*A[h]+drive*xv;
                da+=ssd_mul(delta,decay);
                adj[r]=reset ? 0.0f : adj[r]*alpha;
            }
        }
        dx=simd_sum(dx); ddelta=simd_sum(ddelta); da=simd_sum(da); pre_y=simd_sum(pre_y);
        if (lane==0) {
            dx=ssd_mul(delta,dx);
            uint didx=h*(D_MODE==2 ? P : 1)+(D_MODE==2 ? p : 0);
            if (D_MODE) { dx=ssd_add(dx,effective_dy*D[didx]); pre_y+=D[didx]*xv; }
            float derivative=ssd_in_limits(unbounded,Limits[0],Limits[1]) ? 1.0f : 0.0f;
            if (SOFTPLUS && raw<=20.0f) derivative=derivative>0.0f ? ssd_sigmoid(raw) : 0.0f;
            ddelta=ssd_mul(derivative,ddelta);
            DX[xi]=dx; DtPart[xi]=ddelta;
            if (HAS_Z) DZ[xi]=dy*pre_y*sig*(1.0f+zv*(1.0f-sig));
            ssd_kahan(a_total,a_error,da);
            ssd_kahan(d_total,d_error,effective_dy*xv);
            ssd_kahan(bias_total,bias_error,ddelta);
        }
    }
}
if (lane==0) {
    uint i=(bh*CHUNKS+owned_chunk)*P+p;
    APart[i]=a_total; DPart[i]=d_total; BiasPart[i]=bias_total;
}
for (uint r=0; r<R; ++r) {
    uint n=lane+32*r;
    if (n<N && (!CHUNK_PARALLEL || owned_chunk==0)) DS0[(bh*P+p)*N+n]=adj[r];
}
