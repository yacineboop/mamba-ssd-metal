const uint lane=thread_position_in_grid.x, n=thread_position_in_grid.y;
const uint CHUNKS=CHUNK_PARALLEL ? K-1 : 1;
const uint bg=thread_position_in_grid.z/CHUNKS;
const uint owned_chunk=thread_position_in_grid.z%CHUNKS;
constexpr uint OWNERS=HEAD_PARALLEL ? H : G;
if (n>=N || bg>=BS*OWNERS) return;
const uint b=bg/OWNERS, g=HEAD_PARALLEL ? (bg%H)/(H/G) : bg%G;
const uint first_head=HEAD_PARALLEL ? bg%H : g*(H/G);
const uint end_head=HEAD_PARALLEL ? first_head+1 : (g+1)*(H/G);
constexpr uint RP=(P+31)/32;
float adj[RP], path[Q+1][RP];
for (uint h=first_head; h<end_head; ++h) {
    const uint bh=b*H+h;
    for (uint r=0; r<RP; ++r) {
        uint p=lane+32*r;
        adj[r]=p<P ? DS[(bh*P+p)*N+n] : 0.0f;
    }
    const int last_chunk=CHUNK_PARALLEL ? int(owned_chunk) : int(K)-2;
    const int first_chunk=CHUNK_PARALLEL ? last_chunk : 0;
    for (int ck=last_chunk; ck>=first_chunk; --ck) {
        uint start=uint(ck)*Q, count=min(Q,T-start);
        if (REVERSE_CHECKPOINTS) {
            const uint NC=K-1;
            for (uint r=0;r<RP;++r) {
                uint p=lane+32*r;
                adj[r]=p<P ? AdjCheckpoints[((b*NC+uint(ck))*H*P+h*P+p)*N+n] : 0.0f;
            }
        }
        for (uint r=0; r<RP; ++r) {
            uint p=lane+32*r;
            path[0][r]=p<P ? Checkpoints[((b*K+ck)*H*P+h*P+p)*N+n] : 0.0f;
        }
        for (uint i=0; i<count; ++i) {
            uint t=start+i, bc=((b*T+t)*G+g)*N+n;
            bool reset=HAS_SEQ && Seq[b*T+t]!=(t>0 ? Seq[b*T+t-1] : 0);
            float raw=Dt[(b*T+t)*H+h]+(HAS_BIAS ? Bias[h] : 0.0f);
            float delta=ssd_clamp(SOFTPLUS ? ssd_softplus(raw) : raw,Limits[0],Limits[1]);
            float alpha=exp(ssd_mul(delta,A[h]));
            for (uint r=0; r<RP; ++r) {
                uint p=lane+32*r;
                path[i+1][r]=p<P ? (reset ? 0.0f : alpha*path[i][r])
                    +ssd_mul(delta,X[((b*T+t)*H+h)*P+p])*B[bc] : 0.0f;
            }
        }
        for (int i=int(count)-1; i>=0; --i) {
            uint t=start+uint(i), bc=((b*T+t)*G+g)*N+n;
            bool reset=HAS_SEQ && Seq[b*T+t]!=(t>0 ? Seq[b*T+t-1] : 0);
            float raw=Dt[(b*T+t)*H+h]+(HAS_BIAS ? Bias[h] : 0.0f);
            float delta=ssd_clamp(SOFTPLUS ? ssd_softplus(raw) : raw,Limits[0],Limits[1]);
            float alpha=exp(ssd_mul(delta,A[h])), db=0.0f, dc=0.0f;
            for (uint r=0; r<RP; ++r) {
                uint p=lane+32*r;
                if (p<P) {
                    uint xi=((b*T+t)*H+h)*P+p;
                    float dy=DY[xi];
                    if (HAS_Z) { float z=Z[xi]; dy*=z/(1.0f+exp(-z)); }
                    adj[r]+=dy*C[bc];
                    db+=adj[r]*ssd_mul(delta,X[xi]); dc+=dy*path[i+1][r];
                    adj[r]=reset ? 0.0f : adj[r]*alpha;
                }
            }
            db=simd_sum(db); dc=simd_sum(dc);
            if (lane==0) {
                if (HEAD_PARALLEL) {
                    uint partial=((b*T+t)*H+h)*N+n;
                    DB[partial]=db; DC[partial]=dc;
                } else {
                    float bsum=DB[bc], berr=DBError[bc], csum=DC[bc], cerr=DCError[bc];
                    ssd_kahan(bsum,berr,db); ssd_kahan(csum,cerr,dc);
                    DB[bc]=bsum; DBError[bc]=berr; DC[bc]=csum; DCError[bc]=cerr;
                }
            }
        }
    }
}
