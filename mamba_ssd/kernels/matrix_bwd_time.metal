const uint lane=thread_position_in_grid.x, row=thread_position_in_grid.z;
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
float da=0.0f,ae=0.0f,bias=0.0f,be=0.0f;
for (uint i=lane;i<Q;i+=32) {
    uint t=c*Q+i;
    if (t>=T) continue;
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
    uint di=(b*T+t)*H+h;
    float raw=float(Dt[di])+(HAS_BIAS ? Bias[h] : 0.0f);
    float unbounded=SOFTPLUS ? ssd_softplus(raw) : raw;
    float derivative=ssd_in_limits(unbounded,Limits[0],Limits[1]) ? 1.0f : 0.0f;
    if (SOFTPLUS && raw<=20.0f) derivative=derivative>0.0f ? ssd_sigmoid(raw) : 0.0f;
    float ddt=ssd_mul(derivative,A[h]*k+bdot);
    DDt[di]=ddt;
    ssd_kahan(da,ae,ssd_mul(Delta[di],k));
    ssd_kahan(bias,be,ddt);
}
da=simd_sum(da);bias=simd_sum(bias);
if (lane==0) { APart[(b*H+h)*NC+c]=da;BiasPart[(b*H+h)*NC+c]=bias; }
