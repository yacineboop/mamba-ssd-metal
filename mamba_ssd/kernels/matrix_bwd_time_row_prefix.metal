const uint i=thread_position_in_grid.x, lane=i%32, sg=i/32;
const uint row=thread_position_in_grid.z;
const uint NC=K-1;
constexpr uint NT=(N+7)/8, NSG=(Q+31)/32;
if (row>=BS*NC*H) return;
const uint b=row/(NC*H),c=(row/H)%NC,h=row%H,g=h/(H/G);
const uint t=c*Q+i,L=min(uint(Q),uint(T-c*Q));
const bool valid=i<Q && t<T;
threadgroup float2 row_sums[NSG];
threadgroup float2 tg_bc[Q];
threadgroup float2 tg_bb[Q];
threadgroup float row_carry;
float full=0.0f,fe=0.0f;
if (sg==0) {
    uint t_end=min((c+1)*Q,T)-1;
    int prev_seq=HAS_SEQ ? (c>0 ? Seq[b*T+c*Q-1] : 0) : 0;
    int last_seq=HAS_SEQ ? Seq[b*T+t_end] : 0;
    if (!HAS_SEQ || prev_seq==last_seq) {
        float prefix_end=ssd_prefix_decay(Prefix,row,Q-1);
        for (uint pn=lane;pn<P*N;pn+=32) {
            float state=Checkpoints[((b*K+c)*H+h)*P*N+pn];
            float adj=DStates[((b*NC+c)*H+h)*P*N+pn];
            ssd_kahan(full,fe,(state*prefix_end)*adj);
        }
        full=simd_sum(full);
    }
    if (lane==0) row_carry=full;
}
if (i<Q) {
    float2 csum=float2(0.0f),bsum=float2(0.0f);
    if (t<T) {
        uint bt=((b*T+t)*H+h)*NT;
        for (uint n=0;n<NT;++n) {
            csum=ssd_row_add2(csum,float2(BoundaryC[bt+n],0.0f));
            bsum=ssd_row_add2(bsum,float2(BoundaryB[bt+n],0.0f));
        }
    }
    tg_bc[i]=csum;
    tg_bb[i]=bsum;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
full=row_carry;
float k=full,ke=0.0f;
bool replay=!isfinite(k);
for (uint u=0;u<L;++u) {
    float term=0.0f;
    if (i<u) {
        float weighted=WeightedXY[(row*Q+u)*Q+i];
        float cb=CB[(((b*NC+c)*G+g)*Q+u)*Q+i];
        term=weighted*cb;
    }
    float2 scan=float2(term,0.0f);
    for (ushort offset=1;offset<32;offset*=2) {
        float2 previous=float2(simd_shuffle_up(scan.x,offset),simd_shuffle_up(scan.y,offset));
        if (lane>=offset) scan=ssd_row_add2(previous,scan);
    }
    if (lane==31) row_sums[sg]=scan;
    float2 local=float2(simd_shuffle_up(scan.x,ushort(1)),simd_shuffle_up(scan.y,ushort(1)));
    if (lane==0) local=float2(0.0f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float2 group_prefix=float2(0.0f);
    for (uint preceding=0;preceding<sg;++preceding)
        group_prefix=ssd_row_add2(group_prefix,row_sums[preceding]);
    float2 prefix=ssd_row_add2(group_prefix,local);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (valid && i<=u) {
        float2 bc_u=tg_bc[u];
        ssd_kahan(k,ke,bc_u.x);
        if (bc_u.y!=0.0f) ssd_kahan(k,ke,bc_u.y);
        if (i>0) {
            replay=replay || !all(isfinite(prefix));
            ssd_kahan(k,ke,prefix.x);
            if (prefix.y!=0.0f) ssd_kahan(k,ke,prefix.y);
        }
    }
    replay=replay || !isfinite(k) || !isfinite(ke);
}
if (valid) {
    for (uint j=0;j<i;++j) {
        float2 bb_j=tg_bb[j];
        ssd_kahan(k,ke,bb_j.x);
        if (bb_j.y!=0.0f) ssd_kahan(k,ke,bb_j.y);
    }
    replay=replay || !isfinite(k) || !isfinite(ke);
    if (replay) {
        k=full;ke=0.0f;
        for (uint u=i;u<L;++u) {
            uint bt=((b*T+c*Q+u)*H+h)*NT;
            for (uint n=0;n<NT;++n) ssd_kahan(k,ke,BoundaryC[bt+n]);
            for (uint j=0;j<i;++j) {
                float weighted=WeightedXY[(row*Q+u)*Q+j];
                float cb=CB[(((b*NC+c)*G+g)*Q+u)*Q+j];
                ssd_kahan(k,ke,weighted*cb);
            }
        }
        for (uint j=0;j<i;++j) {
            uint bt=((b*T+c*Q+j)*H+h)*NT;
            for (uint n=0;n<NT;++n) ssd_kahan(k,ke,BoundaryB[bt+n]);
        }
    }
    float bdot=0.0f,bde=0.0f;
    for (uint p=0;p<P;++p) {
        uint xi=((b*T+t)*H+h)*P+p;
        ssd_kahan(bdot,bde,float(X[xi])*Acc[xi]);
    }

#if SSD_SOURCE_CB
    float correction=0.0f,correction_error=0.0f;
    for (uint ii=i;ii<Q && c*Q+ii<T;++ii) {
        bool same_seq=!HAS_SEQ || (Seq[b*T+c*Q+ii]==Seq[b*T+t]);
        if (!same_seq) continue;
        float cb=CB[(((b*NC+c)*G+g)*Q+ii)*Q+i];
        float coefficient=cb*ssd_segment_decay(Delta,Prefix,A,row,b,h,i,ii);
        float difference=source_operand_round(coefficient,TYPE_X)-coefficient;
        float xy=0.0f,xy_error=0.0f;
        for (uint p=0;p<P;++p) {
            uint xi=((b*T+t)*H+h)*P+p;
            uint yi=((b*T+c*Q+ii)*H+h)*P+p;
            ssd_kahan(xy,xy_error,float(X[xi])*EffectiveDY[yi]);
        }
        ssd_kahan(correction,correction_error,difference*xy);
    }
    ssd_kahan(bdot,bde,correction);
#endif
    uint di=(b*T+t)*H+h;
    float raw=float(Dt[di])+(HAS_BIAS ? Bias[h] : 0.0f);
    float unbounded=SOFTPLUS ? ssd_softplus(raw) : raw;
    float derivative=ssd_in_limits(unbounded,Limits[0],Limits[1]) ? 1.0f : 0.0f;
    if (SOFTPLUS && raw<=20.0f) derivative=derivative>0.0f ? ssd_sigmoid(raw) : 0.0f;
    float ddt=ssd_mul(derivative,A[h]*k+bdot);
    DDt[di]=ddt;
    TimeA[di]=ssd_mul(Delta[di],k);
    TimeBias[di]=ddt;
}
