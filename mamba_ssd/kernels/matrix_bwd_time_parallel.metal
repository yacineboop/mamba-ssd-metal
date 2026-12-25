const uint global_i=thread_position_in_grid.x;
const uint lane=global_i%32, row=thread_position_in_grid.z;
const uint NC=K-1, NT=(N+7)/8;
if (row>=BS*NC*H) return;
uint b=row/(NC*H),c=(row/H)%NC,h=row%H,g=h/(H/G);
uint t_end=min((c+1)*Q,T)-1;
int prev_seq=HAS_SEQ ? (c>0 ? Seq[b*T+c*Q-1] : 0) : 0;
int last_seq=HAS_SEQ ? Seq[b*T+t_end] : 0;
bool full_keep=!HAS_SEQ || (prev_seq==last_seq);
float full=0.0f,fe=0.0f;
if (full_keep) {
    float prefix_end=ssd_prefix_decay(Prefix,row,Q-1);
    for (uint pn=lane;pn<P*N;pn+=32) {
        float state=Checkpoints[((b*K+c)*H+h)*P*N+pn];
        float adj=DStates[((b*NC+c)*H+h)*P*N+pn];
        ssd_kahan(full,fe,(state*prefix_end)*adj);
    }
    full=simd_sum(full);
}
uint i=global_i;
if (i<Q) {
    uint t=c*Q+i;
    if (t>=T) return;
    float k=full,ke=0.0f;
    for (uint ii=i;ii<Q && c*Q+ii<T;++ii) {
        uint bt=((b*T+c*Q+ii)*H+h)*NT;
        for (uint n=0;n<NT;++n) ssd_kahan(k,ke,BoundaryC[bt+n]);
        for (uint j=0;j<i;++j) {
            float weighted=WeightedXY[(row*Q+ii)*Q+j];
            float cb=CB[(((b*NC+c)*G+g)*Q+ii)*Q+j];
            ssd_kahan(k,ke,weighted*cb);
        }
    }
    for (uint j=0;j<i;++j) {
        uint bt=((b*T+c*Q+j)*H+h)*NT;
        for (uint n=0;n<NT;++n) ssd_kahan(k,ke,BoundaryB[bt+n]);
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
