const uint lane=thread_position_in_grid.x, p=thread_position_in_grid.y;
const uint bh=thread_position_in_grid.z;
if (p>=P || bh>=BS*H) return;
const uint NC=K-1;
uint b=bh/H,h=bh%H;
float state[R];
for (uint r=0;r<R;++r) {
    uint n=lane+32*r;
    state[r]=n<N ? S0[(bh*P+p)*N+n] : 0.0f;
    if (n<N) Checkpoints[((b*K)*H*P+h*P+p)*N+n]=state[r];
}
int prev_seq=0;
for (uint c=0;c<NC;++c) {
    uint row=(b*NC+c)*H+h;
    uint t_end=min((c+1)*Q,T)-1;
    int end_seq=HAS_SEQ ? Seq[b*T+t_end] : 0;
    bool keep=!HAS_SEQ || (end_seq==prev_seq);
    float alpha=keep ? ssd_prefix_decay(Prefix,row,Q-1) : 0.0f;
    prev_seq=end_seq;
    for (uint r=0;r<R;++r) {
        uint n=lane+32*r;
        if (n<N) {
            state[r]=(keep ? alpha*state[r] : 0.0f)+U[(row*P+p)*N+n];
            Checkpoints[((b*K+c+1)*H*P+h*P+p)*N+n]=state[r];
        }
    }
}
for (uint r=0;r<R;++r) {
    uint n=lane+32*r;
    if (n<N) Final[(bh*P+p)*N+n]=state[r];
}
