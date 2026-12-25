const uint b = (LAYOUT == 0) ? (thread_position_in_grid.z / D_DIM) : thread_position_in_grid.z;
const uint d = (LAYOUT == 0) ? (thread_position_in_grid.z % D_DIM) : thread_position_in_grid.x;
const uint t = (LAYOUT == 0) ? thread_position_in_grid.x : thread_position_in_grid.y;
if (b >= BS || d >= D_DIM) return;

if (RETURN_FINAL && t == 0 && S_FINAL > 0) {
    const int end_seq = (HAS_SEQ && L > 0) ? Seq[b * L + (L - 1)] : 0;
    const uint f_base = (b * D_DIM + d) * S_FINAL;
    for (uint m = 0; m < S_FINAL; ++m) {
        int pos = int(L) - int(S_FINAL - m);
        float f_val = 0.0f;
        if (pos >= 0) {
            uint upos = uint(pos);
            if (!HAS_SEQ || Seq[b * L + upos] == end_seq) {
                uint x_i = b * X_SB + d * X_SD + upos * X_SL;
                f_val = float(X[x_i]);
            }
        } else if (HAS_INIT) {
            int init_col = int(S_INIT) + pos;
            if (init_col >= 0 && (!HAS_SEQ || end_seq == 0)) {
                f_val = float(InitState[(b * D_DIM + d) * S_INIT + uint(init_col)]);
            }
        }
        FinalStates[f_base + m] = f_val;
    }
}

if (t >= L) return;

const int cur_seq = HAS_SEQ ? Seq[b * L + t] : 0;
float acc = HAS_BIAS ? float(Bias[d]) : 0.0f;
const uint w_base = d * W;

for (uint k = 0; k < W; ++k) {
    int src_t = int(t) - int(W - 1 - k);
    float x_val = 0.0f;
    if (src_t >= 0) {
        uint ut = uint(src_t);
        if (!HAS_SEQ || Seq[b * L + ut] == cur_seq) {
            uint x_i = b * X_SB + d * X_SD + ut * X_SL;
            x_val = float(X[x_i]);
        }
    } else if (HAS_INIT) {
        int init_col = int(S_INIT) + src_t;
        if (init_col >= 0 && (!HAS_SEQ || cur_seq == 0)) {
            x_val = float(InitState[(b * D_DIM + d) * S_INIT + uint(init_col)]);
        }
    }
    acc += float(Weight[w_base + k]) * x_val;
}

if (ACT == 1) {
    acc = acc / (1.0f + exp(-acc));
}
const uint out_i = (LAYOUT == 0) ? ((b * D_DIM + d) * L + t) : ((b * L + t) * D_DIM + d);
Out[out_i] = acc;
