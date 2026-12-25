const uint tid = thread_position_in_grid.x;
const uint sg = tid / 32, lane = tid % 32;
const uint bd = thread_position_in_grid.z;
if (bd >= BS * D_DIM) return;
const uint b = bd / D_DIM, d = bd % D_DIM;
const uint g_b = (B_MODE == 1) ? (d / (D_DIM / G_B)) : 0u;
const uint g_c = (C_MODE == 1) ? (d / (D_DIM / G_C)) : 0u;
const float bias_val = HAS_BIAS ? float(Bias[d]) : 0.0f;
const float d_skip = HAS_D ? float(D[d]) : 0.0f;

threadgroup float s_carry[N];
threadgroup float2 warp_totals[4];
threadgroup uint warp_sub_flags[4];

for (uint n = tid; n < N; n += 128) {
    s_carry[n] = HAS_INIT ? float(InitState[bd * N + n]) : 0.0f;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

for (uint c = 0; c < NC; ++c) {
    const uint t = c * 128 + tid;
    const uint tail_tid = min((c + 1) * 128, L) - 1 - c * 128;
    const bool valid = (t < L);
    float u_val = 0.0f, dt_val = 0.0f, du_val = 0.0f;
    bool reset = false;
    if (valid) {
        const uint idx = bd * L + t;
        u_val = float(U[idx]);
        float raw = HAS_BIAS ? ssd_add(float(Delta[idx]), bias_val) : float(Delta[idx]);
        float unbounded = SOFTPLUS ? ssd_softplus(raw) : raw;
        dt_val = ssd_clamp(unbounded, Limits[0], Limits[1]);
        du_val = ssd_scan_mul(dt_val, u_val);
        if (HAS_SEQ) {
            int prev_seq = (t > 0) ? Seq[b * L + t - 1] : 0;
            reset = (Seq[b * L + t] != prev_seq);
        }
    }

    float y_acc = (valid && HAS_D) ? ssd_scan_mul(d_skip, u_val) : 0.0f;
    float y_err = 0.0f;

    for (uint n = 0; n < N; ++n) {
        const float a_param = float(A[d * N + n]);
        float log_a = 0.0f, b_cur = 0.0f;
        float c_val = 0.0f;
        if (valid) {
            const float b_val = (B_MODE == 0)
                ? float(B[d * N + n])
                : float(B[((b * G_B + g_b) * N + n) * L + t]);
            c_val = (C_MODE == 0)
                ? float(C[d * N + n])
                : float(C[((b * G_C + g_c) * N + n) * L + t]);
            log_a = reset ? -INFINITY : ssd_scan_mul(dt_val, a_param);
            b_cur = ssd_scan_mul(du_val, b_val);
            if (tid == 0) {
                const float carry = s_carry[n];
                if (!reset && !ssd_is_zero(carry)) {
                    const float a0 = ssd_exp(log_a);
                    if (!ssd_is_zero(a0)) {
                        b_cur = ssd_add(ssd_scan_mul(a0, carry), b_cur);
                    }
                }
                log_a = 0.0f;
            }
        }
        const float log_a_neg = (valid && log_a > -INFINITY && log_a < 0.0f) ? log_a : 0.0f;
        const bool warp_sub = (simd_sum(log_a_neg) < -6.5f) || simd_any(
            valid && (ssd_is_small(b_cur) || ssd_is_small(c_val))
        );

        if (!warp_sub) {
            for (ushort offset = 1; offset < 32; offset <<= 1) {
                float log_a_prev = simd_shuffle_up(log_a, offset);
                float b_prev = simd_shuffle_up(b_cur, offset);
                if (lane >= offset && log_a != -INFINITY) {
                    if (!ssd_is_zero(b_prev)) {
                        b_cur = exp(log_a) * b_prev + b_cur;
                    }
                    log_a = (log_a_prev == -INFINITY) ? -INFINITY : (log_a + log_a_prev);
                }
            }
        } else {
            for (ushort offset = 1; offset < 32; offset <<= 1) {
                float log_a_prev = simd_shuffle_up(log_a, offset);
                float b_prev = simd_shuffle_up(b_cur, offset);
                if (lane >= offset && log_a != -INFINITY) {
                    if (!ssd_is_zero(b_prev)) {
                        float a_step = ssd_exp(log_a);
                        if (!ssd_is_zero(a_step)) {
                            b_cur = ssd_add(ssd_scan_mul(a_step, b_prev), b_cur);
                        }
                    }
                    log_a = (log_a_prev == -INFINITY) ? -INFINITY : (log_a + log_a_prev);
                }
            }
        }
        if (lane == 31) {
            warp_totals[sg] = float2(log_a, b_cur);
            warp_sub_flags[sg] = uint(warp_sub || ssd_is_small(b_cur));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const bool any_sub =
            (warp_sub_flags[0] | warp_sub_flags[1] | warp_sub_flags[2] | warp_sub_flags[3]) != 0u;
        float b_pref = 0.0f;
        if (!any_sub) {
            for (uint w = 0; w < sg; ++w) {
                float2 wt = warp_totals[w];
                if (wt.x == -INFINITY || ssd_is_zero(b_pref)) {
                    b_pref = wt.y;
                } else {
                    b_pref = exp(wt.x) * b_pref + wt.y;
                }
            }
            const float h_tn = (log_a == -INFINITY || ssd_is_zero(b_pref))
                ? b_cur
                : (exp(log_a) * b_pref + b_cur);
            if (valid) {
                ssd_neumaier(y_acc, y_err, ssd_scan_mul(c_val, h_tn));
            }
            if (tid == tail_tid) {
                s_carry[n] = h_tn;
                if (SAVE_CHUNKS) {
                    ChunkStates[(bd * NC + c) * N + n] = h_tn;
                }
                if (c + 1 == NC) {
                    LastState[bd * N + n] = h_tn;
                }
            }
        } else {
            for (uint w = 0; w < sg; ++w) {
                float2 wt = warp_totals[w];
                if (wt.x == -INFINITY || ssd_is_zero(b_pref)) {
                    b_pref = wt.y;
                } else {
                    float aw = ssd_exp(wt.x);
                    b_pref = ssd_is_zero(aw) ? wt.y : ssd_add(ssd_scan_mul(aw, b_pref), wt.y);
                }
            }
            float h_tn;
            if (log_a == -INFINITY || ssd_is_zero(b_pref)) {
                h_tn = b_cur;
            } else {
                float al = ssd_exp(log_a);
                h_tn = ssd_is_zero(al) ? b_cur : ssd_add(ssd_scan_mul(al, b_pref), b_cur);
            }
            if (valid) {
                ssd_neumaier(y_acc, y_err, ssd_scan_mul(c_val, h_tn));
            }
            if (tid == tail_tid) {
                s_carry[n] = h_tn;
                if (SAVE_CHUNKS) {
                    ChunkStates[(bd * NC + c) * N + n] = h_tn;
                }
                if (c + 1 == NC) {
                    LastState[bd * N + n] = h_tn;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (valid) {
        const uint idx = bd * L + t;
        float y_out = ssd_add(y_acc, y_err);
        if (HAS_Z) {
            float z_val = float(Z[idx]);
            float gate = z_val / (1.0f + exp(-z_val));
            y_out = ssd_scan_mul(y_out, gate);
        }
        Out[idx] = y_out;
    }
}
