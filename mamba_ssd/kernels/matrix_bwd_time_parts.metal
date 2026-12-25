const uint lane=thread_position_in_grid.x, row=thread_position_in_grid.z;
const uint NC=K-1;
if (row>=BS*NC*H) return;
uint b=row/(NC*H),c=(row/H)%NC,h=row%H;
float da=0.0f,ae=0.0f,bias=0.0f,be=0.0f;
for (uint i=lane;i<Q;i+=32) {
    uint t=c*Q+i;
    if (t>=T) continue;
    uint di=(b*T+t)*H+h;
    ssd_kahan(da,ae,TimeA[di]);
    ssd_kahan(bias,be,TimeBias[di]);
}
da=simd_sum(da);bias=simd_sum(bias);
if (lane==0) { APart[(b*H+h)*NC+c]=da;BiasPart[(b*H+h)*NC+c]=bias; }
