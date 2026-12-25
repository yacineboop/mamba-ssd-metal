const uint tid = thread_position_in_grid.x;
const uint sg = tid / 32, lane = tid % 32;
const uint NC = (L + 127u) / 128u;
const uint num_buckets = D_COUNT / BUCKET_SIZE;
const uint idx_bb = thread_position_in_grid.z;
if (idx_bb >= BS * num_buckets) return;
const uint b = idx_bb / num_buckets, bucket_local = idx_bb % num_buckets;
const uint out_bb = b * num_buckets + bucket_local;

threadgroup float s_psi_carry[N];
threadgroup float s_da[N];
threadgroup float s_da_err[N];
threadgroup float s_db_const[B_MODE == 0 ? N : 1];
threadgroup float s_db_err[B_MODE == 0 ? N : 1];
threadgroup float s_dc_const[C_MODE == 0 ? N : 1];
threadgroup float s_dc_err[C_MODE == 0 ? N : 1];
threadgroup float s_log_a[128];
threadgroup float s_h[128];
threadgroup float2 warp_totals[4];
threadgroup float2 warp_rev_totals[4];
threadgroup uint warp_sub_flags[4];
threadgroup uint warp_rev_sub_flags[4];
threadgroup float4 warp_sums4[4];

for (uint ch = 0; ch < BUCKET_SIZE; ++ch) {
    if (ch > 0) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint d_local = bucket_local * BUCKET_SIZE + ch;
    const uint d = D_OFFSET + d_local;
    const uint bd = b * D_DIM + d;
    const uint out_bd = b * D_COUNT + d_local;
    const uint g_b = (B_MODE == 1) ? (d / (D_DIM / G_B)) : 0u;
    const uint g_c = (C_MODE == 1) ? (d / (D_DIM / G_C)) : 0u;
    const float bias_val = HAS_BIAS ? float(Bias[d]) : 0.0f;
    const float d_skip = HAS_D ? float(D[d]) : 0.0f;

for (uint n = tid; n < N; n += 128) {
    s_psi_carry[n] = DSLast[bd * N + n];
    s_da[n] = 0.0f;
    s_da_err[n] = 0.0f;
    if (B_MODE == 0) {
        s_db_const[n] = 0.0f;
        s_db_err[n] = 0.0f;
    }
    if (C_MODE == 0) {
        s_dc_const[n] = 0.0f;
        s_dc_err[n] = 0.0f;
    }
}
float dd_thread = 0.0f, dd_err = 0.0f;
float dbias_thread = 0.0f, dbias_err = 0.0f;
threadgroup_barrier(mem_flags::mem_threadgroup);

for (int ci = int(NC) - 1; ci >= 0; --ci) {
    const uint c = uint(ci);
    const uint t = c * 128 + tid;
    const uint t_end = min((c + 1) * 128, L) - 1;
    const bool valid = (t < L);

    float u_val = 0.0f, raw = 0.0f, unbounded = 0.0f, dt_val = 0.0f, du_val = 0.0f;
    float dout_raw = 0.0f, z_val = 0.0f, sig_z = 1.0f, dy_eff = 0.0f;
    bool reset = false;
    if (valid) {
        const uint idx = bd * L + t;
        u_val = float(U[idx]);
        raw = HAS_BIAS ? ssd_add(float(Delta[idx]), bias_val) : float(Delta[idx]);
        unbounded = SOFTPLUS ? ssd_softplus(raw) : raw;
        dt_val = ssd_clamp(unbounded, Limits[0], Limits[1]);
        du_val = ssd_scan_mul(dt_val, u_val);
        dout_raw = float(DOut[idx]);
        if (HAS_Z) {
            z_val = float(Z[idx]);
            sig_z = 1.0f / (1.0f + precise::exp(-z_val));
            float prod = ssd_scan_mul(ssd_scan_mul(dout_raw, z_val), sig_z);
            dy_eff = isfinite(prod)
                ? prod
                : ssd_scan_mul(dout_raw, ssd_scan_mul(z_val, ssd_sigmoid(z_val)));
        } else {
            dy_eff = dout_raw;
        }
        if (HAS_D) {
            if (ssd_is_tiny(dout_raw) || ssd_is_tiny(u_val) || (HAS_Z && ssd_is_tiny(sig_z))) {
                ssd_neumaier(dd_thread, dd_err, ssd_scan_mul(dy_eff, u_val));
            } else {
                float dx = dout_raw * u_val;
                float dxe = isfinite(dx) ? fma(dout_raw, u_val, -dx) : 0.0f;
                if (HAS_Z) {
                    float dxz = dx * z_val;
                    float dxze = fma(dx, z_val, -dxz) + dxe * z_val;
                    float val = dxz * sig_z;
                    float err = fma(dxz, sig_z, -val) + dxze * sig_z;
                    if (!isfinite(val) || !isfinite(err)) {
                        val = dy_eff * u_val;
                        err = isfinite(val) ? fma(dy_eff, u_val, -val) : 0.0f;
                    }
                    ssd_neumaier(dd_thread, dd_err, val);
                    ssd_neumaier(dd_thread, dd_err, err);
                } else {
                    ssd_neumaier(dd_thread, dd_err, dx);
                    ssd_neumaier(dd_thread, dd_err, dxe);
                }
            }
        }
        if (HAS_SEQ) {
            int prev_seq = (t > 0) ? Seq[b * L + t - 1] : 0;
            reset = (Seq[b * L + t] != prev_seq);
        }
    }
    float y_pre = (valid && HAS_D) ? ssd_scan_mul(d_skip, u_val) : 0.0f;
    float y_pre_err = 0.0f;
    float du_bdot = 0.0f, du_bdot_err = 0.0f;
    float ddt_acc = 0.0f, ddt_err = 0.0f;
    if (ci < int(NC) - 1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint n = 0; n < N; ++n) {
        const float h_chunk_in = (c > 0)
            ? ChunkStates[(bd * NC + (c - 1)) * N + n]
            : (HAS_INIT ? float(InitState[bd * N + n]) : 0.0f);
        const float a_param = float(A[d * N + n]);
        float b_val = 0.0f, c_val = 0.0f;
        float log_a_step = -INFINITY;
        float a_tilde = 0.0f;
        float log_a = 0.0f, b_cur = 0.0f;
        if (valid) {
            b_val = (B_MODE == 0)
                ? float(B[d * N + n])
                : float(B[((b * G_B + g_b) * N + n) * L + t]);
            c_val = (C_MODE == 0)
                ? float(C[d * N + n])
                : float(C[((b * G_C + g_c) * N + n) * L + t]);
            log_a_step = reset ? -INFINITY : ssd_scan_mul(dt_val, a_param);
            a_tilde = reset ? 0.0f : ssd_exp(log_a_step);
            log_a = log_a_step;
            b_cur = ssd_scan_mul(du_val, b_val);
            if (tid == 0) {
                if (!ssd_is_zero(a_tilde) && !ssd_is_zero(h_chunk_in)) {
                    b_cur = ssd_add(ssd_scan_mul(a_tilde, h_chunk_in), b_cur);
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
                        float as_v = ssd_exp(log_a);
                        if (!ssd_is_zero(as_v)) {
                            b_cur = ssd_add(ssd_scan_mul(as_v, b_prev), b_cur);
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
        s_log_a[tid] = log_a_step;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const bool any_sub =
            (warp_sub_flags[0] | warp_sub_flags[1] | warp_sub_flags[2] | warp_sub_flags[3]) != 0u;
        float b_pref = 0.0f;
        for (uint w = 0; w < sg; ++w) {
            float2 wt = warp_totals[w];
            if (wt.x == -INFINITY || ssd_is_zero(b_pref)) {
                b_pref = wt.y;
            } else if (!any_sub) {
                b_pref = exp(wt.x) * b_pref + wt.y;
            } else {
                float aw = ssd_exp(wt.x);
                b_pref = ssd_is_zero(aw) ? wt.y : ssd_add(ssd_scan_mul(aw, b_pref), wt.y);
            }
        }
        float h_tn;
        if (log_a == -INFINITY || ssd_is_zero(b_pref)) {
            h_tn = b_cur;
        } else if (!any_sub) {
            h_tn = exp(log_a) * b_pref + b_cur;
        } else {
            float al = ssd_exp(log_a);
            h_tn = ssd_is_zero(al) ? b_cur : ssd_add(ssd_scan_mul(al, b_pref), b_cur);
        }
        s_h[tid] = h_tn;

        float log_r = 0.0f, g_cur = 0.0f;
        if (valid) {
            log_r = (t < t_end) ? s_log_a[tid + 1] : -INFINITY;
            const float gy = (ssd_is_zero(dy_eff) && !isnan(c_val)) ? 0.0f : ssd_scan_mul(dy_eff, c_val);
            g_cur = ssd_add(gy, (t == t_end) ? s_psi_carry[n] : 0.0f);
        }
        const float log_r_neg = (valid && log_r > -INFINITY && log_r < 0.0f) ? log_r : 0.0f;
        const bool rev_warp_sub = (simd_sum(log_r_neg) < -6.5f) || simd_any(
            valid && ssd_is_small(g_cur)
        );
        if (!rev_warp_sub) {
            for (ushort offset = 1; offset < 32; offset <<= 1) {
                float log_r_next = simd_shuffle_down(log_r, offset);
                float g_next = simd_shuffle_down(g_cur, offset);
                if (lane + offset < 32 && log_r != -INFINITY) {
                    if (!ssd_is_zero(g_next)) {
                        g_cur = exp(log_r) * g_next + g_cur;
                    }
                    log_r = (log_r_next == -INFINITY) ? -INFINITY : (log_r + log_r_next);
                }
            }
        } else {
            for (ushort offset = 1; offset < 32; offset <<= 1) {
                float log_r_next = simd_shuffle_down(log_r, offset);
                float g_next = simd_shuffle_down(g_cur, offset);
                if (lane + offset < 32 && log_r != -INFINITY) {
                    if (!ssd_is_zero(g_next)) {
                        float rs_v = ssd_exp(log_r);
                        if (!ssd_is_zero(rs_v)) {
                            g_cur = ssd_add(ssd_scan_mul(rs_v, g_next), g_cur);
                        }
                    }
                    log_r = (log_r_next == -INFINITY) ? -INFINITY : (log_r + log_r_next);
                }
            }
        }
        if (lane == 0) {
            warp_rev_totals[sg] = float2(log_r, g_cur);
            warp_rev_sub_flags[sg] = uint(rev_warp_sub || ssd_is_small(g_cur));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const bool rev_any_sub = (
            warp_rev_sub_flags[0]
            | warp_rev_sub_flags[1]
            | warp_rev_sub_flags[2]
            | warp_rev_sub_flags[3]
        ) != 0u;
        float log_r_suf = 0.0f, g_suf = 0.0f;
        for (uint w = sg + 1; w < 4; ++w) {
            float2 wt = warp_rev_totals[w];
            if (log_r_suf != -INFINITY) {
                if (!ssd_is_zero(wt.y)) {
                    if (!rev_any_sub) {
                        g_suf = exp(log_r_suf) * wt.y + g_suf;
                    } else {
                        float rs = ssd_exp(log_r_suf);
                        g_suf = ssd_is_zero(rs) ? g_suf : ssd_add(ssd_scan_mul(rs, wt.y), g_suf);
                    }
                }
                log_r_suf = (wt.x == -INFINITY) ? -INFINITY : (log_r_suf + wt.x);
            }
        }
        float psi;
        if (log_r == -INFINITY || ssd_is_zero(g_suf)) {
            psi = g_cur;
        } else if (!rev_any_sub) {
            psi = exp(log_r) * g_suf + g_cur;
        } else {
            float rl = ssd_exp(log_r);
            psi = ssd_is_zero(rl) ? g_cur : ssd_add(ssd_scan_mul(rl, g_suf), g_cur);
        }
        const float h_prev = (tid == 0) ? h_chunk_in : s_h[tid - 1];

        float da_term = 0.0f, db_term = 0.0f, dc_term = 0.0f;
        if (valid) {
            ssd_neumaier(y_pre, y_pre_err, ssd_scan_mul(c_val, h_tn));
            const bool psi_zero = ssd_is_zero(psi);
            const float g_drive = (psi_zero && !isnan(b_val)) ? 0.0f : ssd_scan_mul(psi, b_val);
            float g_decay = 0.0f;
            if (!reset) {
                if (psi_zero && !isnan(h_prev) && !isnan(a_tilde)) {
                    g_decay = 0.0f;
                } else {
                    const float ph = ssd_scan_mul(psi, h_prev);
                    g_decay = isfinite(ph)
                        ? ssd_scan_mul(ph, a_tilde)
                        : ssd_scan_mul(psi, ssd_scan_mul(h_prev, a_tilde));
                }
            }
            ssd_neumaier(du_bdot, du_bdot_err, g_drive);
            ssd_neumaier(ddt_acc, ddt_err, ssd_scan_mul(g_drive, u_val));
            ssd_neumaier(ddt_acc, ddt_err, ssd_scan_mul(g_decay, a_param));
            da_term = ssd_scan_mul(dt_val, g_decay);
            db_term = (psi_zero && !isnan(du_val)) ? 0.0f : ssd_scan_mul(psi, du_val);
            dc_term = (ssd_is_zero(dy_eff) && !isnan(h_tn)) ? 0.0f : ssd_scan_mul(dy_eff, h_tn);
            if (B_MODE == 1) {
                const uint bi = (out_bb * N + n) * L + t;
                DBOut[bi] = (ch == 0) ? db_term : ssd_add(DBOut[bi], db_term);
            }
            if (C_MODE == 1) {
                const uint ci_idx = (out_bb * N + n) * L + t;
                DCOut[ci_idx] = (ch == 0) ? dc_term : ssd_add(DCOut[ci_idx], dc_term);
            }
        }

        const float da_w = ssd_simd_sum(da_term);
        const float db_w = (B_MODE == 0) ? ssd_simd_sum(db_term) : 0.0f;
        const float dc_w = (C_MODE == 0) ? ssd_simd_sum(dc_term) : 0.0f;
        if (lane == 0) {
            warp_sums4[sg] = float4(da_w, db_w, dc_w, 0.0f);
        }
        if (tid == 0) {
            const float psi_in = (ssd_is_zero(a_tilde) || (ssd_is_zero(psi) && !isnan(a_tilde)))
                ? 0.0f
                : ssd_scan_mul(a_tilde, psi);
            s_psi_carry[n] = psi_in;
            if (HAS_INIT && c == 0) {
                DS0[out_bd * N + n] = psi_in;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0) {
            float tot_x = ssd_add(
                ssd_add(warp_sums4[0].x, warp_sums4[1].x),
                ssd_add(warp_sums4[2].x, warp_sums4[3].x)
            );
            float da_v = s_da[n], da_e = s_da_err[n];
            ssd_neumaier(da_v, da_e, tot_x);
            s_da[n] = da_v;
            s_da_err[n] = da_e;
            if (B_MODE == 0) {
                float tot_y = ssd_add(
                    ssd_add(warp_sums4[0].y, warp_sums4[1].y),
                    ssd_add(warp_sums4[2].y, warp_sums4[3].y)
                );
                float db_v = s_db_const[n], db_e = s_db_err[n];
                ssd_neumaier(db_v, db_e, tot_y);
                s_db_const[n] = db_v;
                s_db_err[n] = db_e;
            }
            if (C_MODE == 0) {
                float tot_z = ssd_add(
                    ssd_add(warp_sums4[0].z, warp_sums4[1].z),
                    ssd_add(warp_sums4[2].z, warp_sums4[3].z)
                );
                float dc_v = s_dc_const[n], dc_e = s_dc_err[n];
                ssd_neumaier(dc_v, dc_e, tot_z);
                s_dc_const[n] = dc_v;
                s_dc_err[n] = dc_e;
            }
        }
    }

    if (valid) {
        const uint out_idx = out_bd * L + t;
        float du_out = ssd_scan_mul(dt_val, ssd_add(du_bdot, du_bdot_err));
        if (HAS_D) {
            du_out = ssd_add(du_out, ssd_scan_mul(d_skip, dy_eff));
        }
        DU[out_idx] = du_out;
        float derivative = ssd_in_limits(unbounded, Limits[0], Limits[1]) ? 1.0f : 0.0f;
        if (SOFTPLUS && raw <= 20.0f) {
            derivative = (derivative > 0.0f) ? ssd_sigmoid(raw) : 0.0f;
        }
        float ddelta = ssd_scan_mul(derivative, ssd_add(ddt_acc, ddt_err));
        DDelta[out_idx] = ddelta;
        if (HAS_BIAS) {
            ssd_neumaier(dbias_thread, dbias_err, ddelta);
        }
        if (HAS_Z) {
            float y_tot = ssd_add(y_pre, y_pre_err);
            float dsilu = ssd_scan_mul(sig_z, 1.0f + z_val * (1.0f - sig_z));
            float dy_dz = ssd_scan_mul(dout_raw, dsilu);
            DZ[out_idx] = isfinite(dy_dz)
                ? ssd_scan_mul(dy_dz, y_tot)
                : ssd_scan_mul(dout_raw, ssd_scan_mul(y_tot, dsilu));
        }
    }
}

threadgroup_barrier(mem_flags::mem_threadgroup);
if (HAS_D) {
    bool dd_sub = simd_any(ssd_is_subnormal(dd_thread) || ssd_is_subnormal(dd_err));
    if (dd_sub) {
        dd_thread = ssd_simd_sum(ssd_add(dd_thread, dd_err));
        dd_err = 0.0f;
    } else {
        for (ushort offset = 16; offset > 0; offset >>= 1) {
            float other = simd_shuffle_down(dd_thread, offset);
            float oerr = simd_shuffle_down(dd_err, offset);
            if (lane + offset < 32) {
                ssd_neumaier(dd_thread, dd_err, other);
                ssd_neumaier(dd_thread, dd_err, oerr);
            }
        }
    }
}
if (HAS_BIAS) {
    bool dbias_sub = simd_any(ssd_is_subnormal(dbias_thread) || ssd_is_subnormal(dbias_err));
    if (dbias_sub) {
        dbias_thread = ssd_simd_sum(ssd_add(dbias_thread, dbias_err));
        dbias_err = 0.0f;
    } else {
        for (ushort offset = 16; offset > 0; offset >>= 1) {
            float other = simd_shuffle_down(dbias_thread, offset);
            float oerr = simd_shuffle_down(dbias_err, offset);
            if (lane + offset < 32) {
                ssd_neumaier(dbias_thread, dbias_err, other);
                ssd_neumaier(dbias_thread, dbias_err, oerr);
            }
        }
    }
}
if (lane == 0) {
    warp_sums4[sg] = float4(dd_thread, dd_err, dbias_thread, dbias_err);
}
threadgroup_barrier(mem_flags::mem_threadgroup);

for (uint n = tid; n < N; n += 128) {
    DAPart[out_bd * N + n] = ssd_add(s_da[n], s_da_err[n]);
    if (B_MODE == 0) DBOut[out_bd * N + n] = ssd_add(s_db_const[n], s_db_err[n]);
    if (C_MODE == 0) DCOut[out_bd * N + n] = ssd_add(s_dc_const[n], s_dc_err[n]);
}
if (tid == 0) {
    if (HAS_D) {
        float ds = 0.0f, de = 0.0f;
        for (uint w = 0; w < 4; ++w) {
            ssd_neumaier(ds, de, warp_sums4[w].x);
            ssd_neumaier(ds, de, warp_sums4[w].y);
        }
        DDPart[out_bd] = ssd_add(ds, de);
    }
    if (HAS_BIAS) {
        float bs_v = 0.0f, be_v = 0.0f;
        for (uint w = 0; w < 4; ++w) {
            ssd_neumaier(bs_v, be_v, warp_sums4[w].z);
            ssd_neumaier(bs_v, be_v, warp_sums4[w].w);
        }
        DBiasPart[out_bd] = ssd_add(bs_v, be_v);
    }
}
}
