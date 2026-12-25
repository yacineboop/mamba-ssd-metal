const uint tid = thread_position_in_grid.x;
const uint sg = tid / 32, lane = tid % 32;
const uint bd = thread_position_in_grid.z;
if (bd >= BS * D_DIM) return;
const uint b = bd / D_DIM, d = bd % D_DIM;
const uint NC = (L + 127) / 128;
const uint w_base = d * W;
const float bias_val = HAS_BIAS ? float(Bias[d]) : 0.0f;

float w_reg[W];
float dw_acc[W];
float dw_err[W];
for (uint k = 0; k < W; ++k) {
    w_reg[k] = float(Weight[w_base + k]);
    dw_acc[k] = 0.0f;
    dw_err[k] = 0.0f;
}
float dbias_acc = 0.0f, dbias_err = 0.0f;

threadgroup float s_du[128];
threadgroup float s_du_halo[W > 1 ? (W - 1) : 1];
threadgroup float2 warp_sums2[4];

const int end_seq = (HAS_SEQ && L > 0) ? Seq[b * L + (L - 1)] : 0;

for (uint c = 0; c < NC; ++c) {
    const uint s = c * 128 + tid;
    const bool valid = (s < L);

    float du_self = 0.0f;
    float x_taps[W];
    for (uint k = 0; k < W; ++k) x_taps[k] = 0.0f;

    if (valid) {
        const int cur_seq = HAS_SEQ ? Seq[b * L + s] : 0;
        float u_pre = bias_val;
        for (uint k = 0; k < W; ++k) {
            int src_t = int(s) - int(W - 1 - k);
            float xv = 0.0f;
            if (src_t >= 0) {
                uint ut = uint(src_t);
                if (!HAS_SEQ || Seq[b * L + ut] == cur_seq) {
                    uint x_i = b * X_SB + d * X_SD + ut * X_SL;
                    xv = float(X[x_i]);
                }
            } else if (HAS_INIT) {
                int init_col = int(S_INIT) + src_t;
                if (init_col >= 0 && (!HAS_SEQ || cur_seq == 0)) {
                    xv = float(InitState[(b * D_DIM + d) * S_INIT + uint(init_col)]);
                }
            }
            x_taps[k] = xv;
            u_pre += w_reg[k] * xv;
        }
        uint dy_i = b * DY_SB + d * DY_SD + s * DY_SL;
        float dy_v = float(DOut[dy_i]);
        if (ACT == 1) {
            float sig = 1.0f / (1.0f + precise::exp(-u_pre));
            du_self = dy_v * sig * (1.0f + u_pre * (1.0f - sig));
        } else {
            du_self = dy_v;
        }
        for (uint k = 0; k < W; ++k) {
            ssd_neumaier(dw_acc[k], dw_err[k], du_self * x_taps[k]);
        }
        if (HAS_BIAS) {
            ssd_neumaier(dbias_acc, dbias_err, du_self);
        }
    }
    s_du[tid] = du_self;

    if (W > 1 && tid < W - 1) {
        uint th = (c + 1) * 128 + tid;
        float du_h = 0.0f;
        if (th < L) {
            const int h_seq = HAS_SEQ ? Seq[b * L + th] : 0;
            float u_pre = bias_val;
            for (uint k = 0; k < W; ++k) {
                int src_t = int(th) - int(W - 1 - k);
                float xv = 0.0f;
                if (src_t >= 0) {
                    uint ut = uint(src_t);
                    if (!HAS_SEQ || Seq[b * L + ut] == h_seq) {
                        uint x_i = b * X_SB + d * X_SD + ut * X_SL;
                        xv = float(X[x_i]);
                    }
                } else if (HAS_INIT) {
                    int init_col = int(S_INIT) + src_t;
                    if (init_col >= 0 && (!HAS_SEQ || h_seq == 0)) {
                        xv = float(InitState[(b * D_DIM + d) * S_INIT + uint(init_col)]);
                    }
                }
                u_pre += w_reg[k] * xv;
            }
            uint dy_i = b * DY_SB + d * DY_SD + th * DY_SL;
            float dy_v = float(DOut[dy_i]);
            if (ACT == 1) {
                float sig = 1.0f / (1.0f + precise::exp(-u_pre));
                du_h = dy_v * sig * (1.0f + u_pre * (1.0f - sig));
            } else {
                du_h = dy_v;
            }
        }
        s_du_halo[tid] = du_h;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (valid) {
        const int cur_seq = HAS_SEQ ? Seq[b * L + s] : 0;
        float dx_val = 0.0f;
        for (uint j = 0; j < W; ++j) {
            uint t_out = s + j;
            if (t_out < L && (!HAS_SEQ || Seq[b * L + t_out] == cur_seq)) {
                float du_j = (tid + j < 128) ? s_du[tid + j] : s_du_halo[tid + j - 128];
                dx_val += w_reg[W - 1 - j] * du_j;
            }
        }
        if (RETURN_FINAL && S_FINAL > 0 && s + S_FINAL >= L) {
            uint m = uint(int(S_FINAL) - int(L - s));
            if (!HAS_SEQ || cur_seq == end_seq) {
                dx_val += float(DFinalStates[(b * D_DIM + d) * S_FINAL + m]);
            }
        }
        uint dx_i = (LAYOUT == 0) ? ((b * D_DIM + d) * L + s) : ((b * L + s) * D_DIM + d);
        DX[dx_i] = dx_val;
    }

    if (HAS_INIT && c == 0) {
        for (uint m = tid; m < S_INIT; m += 128) {
            int s_neg = int(m) - int(S_INIT);
            float dinit_val = 0.0f;
            for (uint j = 0; j < W; ++j) {
                int t_out = s_neg + int(j);
                if (t_out >= 0 && uint(t_out) < L) {
                    uint ut = uint(t_out);
                    if (!HAS_SEQ || Seq[b * L + ut] == 0) {
                        float du_t = (ut < 128) ? s_du[ut] : s_du_halo[ut - 128];
                        dinit_val += w_reg[W - 1 - j] * du_t;
                    }
                }
            }
            if (RETURN_FINAL && S_FINAL > 0) {
                int f_col = int(S_FINAL) - int(L) + s_neg;
                if (f_col >= 0 && uint(f_col) < S_FINAL && (!HAS_SEQ || end_seq == 0)) {
                    dinit_val += float(DFinalStates[(b * D_DIM + d) * S_FINAL + uint(f_col)]);
                }
            }
            DInitState[(b * D_DIM + d) * S_INIT + m] = dinit_val;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

for (uint k = 0; k < W; ++k) {
    float wk = dw_acc[k], we = dw_err[k];
    for (ushort offset = 16; offset > 0; offset >>= 1) {
        float other = simd_shuffle_down(wk, offset);
        float oerr = simd_shuffle_down(we, offset);
        if (lane + offset < 32) {
            ssd_neumaier(wk, we, other);
            ssd_neumaier(wk, we, oerr);
        }
    }
    if (lane == 0) warp_sums2[sg] = float2(wk, we);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float ws = 0.0f, wse = 0.0f;
        for (uint w = 0; w < 4; ++w) {
            ssd_neumaier(ws, wse, warp_sums2[w].x);
            ssd_neumaier(ws, wse, warp_sums2[w].y);
        }
        DWPart[bd * W + k] = ssd_add(ws, wse);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
if (HAS_BIAS) {
    float bk = dbias_acc, be = dbias_err;
    for (ushort offset = 16; offset > 0; offset >>= 1) {
        float other = simd_shuffle_down(bk, offset);
        float oerr = simd_shuffle_down(be, offset);
        if (lane + offset < 32) {
            ssd_neumaier(bk, be, other);
            ssd_neumaier(bk, be, oerr);
        }
    }
    if (lane == 0) warp_sums2[sg] = float2(bk, be);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float bs_v = 0.0f, bse = 0.0f;
        for (uint w = 0; w < 4; ++w) {
            ssd_neumaier(bs_v, bse, warp_sums2[w].x);
            ssd_neumaier(bs_v, bse, warp_sums2[w].y);
        }
        DBiasPart[bd] = ssd_add(bs_v, bse);
    }
}
