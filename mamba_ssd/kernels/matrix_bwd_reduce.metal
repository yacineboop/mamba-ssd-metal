const uint index=thread_position_in_grid.x;
const uint NC=K-1;
if (index<BS*T*G*N) {
    uint n=index%N,g=(index/N)%G,bt=index/(G*N);
    const uint S_BC=BC_BUCKETS/G;
    float b=0.0f,be=0.0f,c=0.0f,ce=0.0f;
    for (uint s=g*S_BC;s<(g+1)*S_BC;++s) {
        uint i=(bt*BC_BUCKETS+s)*N+n;
        ssd_kahan(b,be,DBHeads[i]);ssd_kahan(c,ce,DCHeads[i]);
    }
    DB[index]=b;DC[index]=c;
}
if (index<H) {
    float a=0.0f,ae=0.0f,bias=0.0f,be=0.0f,d=0.0f,de=0.0f;
    for (uint b=0;b<BS;++b) for (int c=int(NC)-1;c>=0;--c) {
        uint i=(b*H+index)*NC+uint(c);
        ssd_kahan(a,ae,APart[i]);ssd_kahan(bias,be,BiasPart[i]);
        if (D_MODE==1) for (uint p=0;p<P;++p) {
            ssd_neumaier(d,de,DPart[i*P+p]);
            ssd_neumaier(d,de,DPart[BS*H*NC*P+i*P+p]);
        }
    }
    DA[index]=a;
    if (HAS_BIAS) DBias[index]=bias;
    if (D_MODE==1) DD[index]=d+de;
}
if (D_MODE==2 && index<H*P) {
    uint h=index/P,p=index%P;
    float d=0.0f,de=0.0f;
    for (uint b=0;b<BS;++b) for (int c=int(NC)-1;c>=0;--c) {
        uint i=((b*H+h)*NC+uint(c))*P+p;
        ssd_neumaier(d,de,DPart[i]);
        ssd_neumaier(d,de,DPart[BS*H*NC*P+i]);
    }
    DD[index]=d+de;
}
