const uint index=thread_position_in_grid.x;
const uint CHUNKS=CHUNK_PARALLEL ? K-1 : 1;
if (HEAD_PARALLEL && index<BS*T*G*N) {
    uint n=index%N, g=(index/N)%G, bt=index/(G*N);
    float b=0.0f, be=0.0f, c=0.0f, ce=0.0f;
    for (uint h=g*(H/G); h<(g+1)*(H/G); ++h) {
        uint i=(bt*H+h)*N+n;
        ssd_kahan(b,be,DBHeads[i]); ssd_kahan(c,ce,DCHeads[i]);
    }
    DB[index]=b; DC[index]=c;
}
if (index<BS*T*H) {
    float total=0.0f, error=0.0f;
    for (uint p=0; p<P; ++p) ssd_kahan(total,error,DtPart[index*P+p]);
    DDt[index]=total;
}
if (index<H) {
    float a=0.0f, ae=0.0f, bias=0.0f, be=0.0f, d=0.0f, de=0.0f;
    for (uint b=0; b<BS; ++b) for (uint p=0; p<P; ++p) for (int ck=int(CHUNKS)-1; ck>=0; --ck) {
        uint i=((b*H+index)*CHUNKS+uint(ck))*P+p;
        ssd_kahan(a,ae,APart[i]); ssd_kahan(bias,be,BiasPart[i]);
        if (D_MODE==1) ssd_kahan(d,de,DPart[i]);
    }
    DA[index]=a;
    if (HAS_BIAS) DBias[index]=bias;
    if (D_MODE==1) DD[index]=d;
}
if (D_MODE==2 && index<H*P) {
    float d=0.0f, error=0.0f;
    uint h=index/P, p=index%P;
    for (uint b=0; b<BS; ++b) for (int ck=int(CHUNKS)-1; ck>=0; --ck)
        ssd_kahan(d,error,DPart[((b*H+h)*CHUNKS+uint(ck))*P+p]);
    DD[index]=d;
}
