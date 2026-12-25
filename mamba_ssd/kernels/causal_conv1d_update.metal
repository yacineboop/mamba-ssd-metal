const uint d = thread_position_in_grid.x;
const uint b = thread_position_in_grid.z;
if (b >= BS || d >= D_DIM) return;

int slot = int(b);
if (HAS_STATE_IDX) {
    slot = ConvStateIndices[b];
    if (slot < 0 || uint(slot) >= CACHE_BS) {
        for (uint t = 0; t < T_STEP; ++t) {
            Out[(b * D_DIM + d) * T_STEP + t] = 0.0f;
        }
        return;
    }
}
const uint uslot = uint(slot);
const uint s_base = uslot * S_SB + d * S_SD;
const uint x_base = b * X_SB + d * X_SD;
const uint out_base = (b * D_DIM + d) * T_STEP;
const uint w_base = d * W;
const float bias_val = HAS_BIAS ? float(Bias[d]) : 0.0f;

if (HAS_CACHE_SEQLENS) {
    const uint seq_pos = uint(max(CacheSeqlens[b], 0));
    for (uint t = 0; t < T_STEP; ++t) {
        float acc = bias_val;
        for (uint k = 0; k < W; ++k) {
            int rel = int(t) - int(W - 1 - k);
            float xv = 0.0f;
            if (rel >= 0) {
                xv = float(X[x_base + uint(rel) * X_ST]);
            } else if (STATE_LEN > 0) {
                uint back = uint(-rel) % STATE_LEN;
                uint c_idx = (seq_pos + STATE_LEN - back) % STATE_LEN;
                xv = float(ConvStateIn[s_base + c_idx * S_SW]);
            }
            acc += float(Weight[w_base + k]) * xv;
        }
        if (ACT == 1) {
            acc = acc / (1.0f + exp(-acc));
        }
        Out[out_base + t] = acc;
    }
    if (COPY_STATE_FIRST) {
        for (uint s = 0; s < STATE_LEN; ++s) {
            ConvStateOut[s_base + s * S_SW] = float(ConvStateIn[s_base + s * S_SW]);
        }
    }
    if (STATE_LEN > 0) {
        for (uint t = 0; t < T_STEP; ++t) {
            uint dst_col = (seq_pos + t) % STATE_LEN;
            ConvStateOut[s_base + dst_col * S_SW] = float(X[x_base + t * X_ST]);
        }
    }
    return;
}

for (uint t = 0; t < T_STEP; ++t) {
    float acc = bias_val;
    for (uint k = 0; k < W; ++k) {
        int rel = int(t) - int(W - 1 - k);
        float xv = 0.0f;
        if (rel >= 0) {
            xv = float(X[x_base + uint(rel) * X_ST]);
        } else {
            int s_col = int(STATE_LEN) + rel;
            if (s_col >= 0) {
                xv = float(ConvStateIn[s_base + uint(s_col) * S_SW]);
            }
        }
        acc += float(Weight[w_base + k]) * xv;
    }
    if (ACT == 1) {
        acc = acc / (1.0f + exp(-acc));
    }
    Out[out_base + t] = acc;
}

for (uint s = 0; s < STATE_LEN; ++s) {
    uint combined = T_STEP + s;
    float next_v = (combined < STATE_LEN)
        ? float(ConvStateIn[s_base + combined * S_SW])
        : float(X[x_base + (combined - STATE_LEN) * X_ST]);
    ConvStateOut[s_base + s * S_SW] = next_v;
}
