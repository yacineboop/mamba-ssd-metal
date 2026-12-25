const uint lane=thread_position_in_grid.x,p=thread_position_in_grid.y,row=thread_position_in_grid.z;
const uint NC=K-1;
if (p>=P || row>=BS*NC*H) return;
uint b=row/(NC*H),c=(row/H)%NC,h=row%H;
float d=0.0f,de=0.0f;
for (uint i=lane;i<Q;i+=32) {
    uint t=c*Q+i;
    if (t>=T) continue;
    uint xi=((b*T+t)*H+h)*P+p;
    float dy_v=float(DY[xi]);
    float z=HAS_Z ? float(Z[xi]) : 0.0f;
    float sig=HAS_Z ? 1.0f/(1.0f+precise::exp(-z)) : 1.0f;
    float eff=dy_v;
    if (HAS_Z) {
        float prod=(dy_v*z)*sig;
        eff=isfinite(prod) ? prod : dy_v*(z*ssd_sigmoid(z));
    }
    EffectiveDY[xi]=eff;
    if (SAVE_PRE_GATE && D_MODE) {
        float xv=float(X[xi]);
        float dx=dy_v*xv,dxe=isfinite(dx) ? fma(dy_v,xv,-dx) : 0.0f;
        if (HAS_Z) {
            float dxz=dx*z,dxze=fma(dx,z,-dxz)+dxe*z;
            float value=dxz*sig,error=fma(dxz,sig,-value)+dxze*sig;
            if (!isfinite(value) || !isfinite(error)) {
                value=eff*xv;
                error=isfinite(value) ? fma(eff,xv,-value) : 0.0f;
            }
            ssd_neumaier(d,de,value);ssd_neumaier(d,de,error);
        } else {
            ssd_neumaier(d,de,dx);ssd_neumaier(d,de,dxe);
        }
    }
    if (SAVE_PRE_GATE && HAS_Z) {
        DZ[xi]=dy_v*PreGate[xi]*sig*(1.0f+z*(1.0f-sig));
    }
}
if (SAVE_PRE_GATE) {
    for (uint offset=16;offset>0;offset>>=1) {
        float other=simd_shuffle_down(d,offset),error=simd_shuffle_down(de,offset);
        if (lane+offset<32) {
            ssd_neumaier(d,de,other);
            ssd_neumaier(d,de,error);
        }
    }
    if (lane==0) {
        uint index=((b*H+h)*NC+c)*P+p;
        DPart[index]=d;
        DPart[BS*H*NC*P+index]=de;
    }
}
