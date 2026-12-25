const uint tid = thread_position_in_grid.x % 128;
const uint sg = tid / 32, lane = tid % 32;
const uint m_base = (thread_position_in_grid.x / 128) * 32;
const uint n_base = thread_position_in_grid.y * 32;
const uint row_bucket = thread_position_in_grid.z;
const uint NC = K - 1;
if (row_bucket >= BS * NC * BC_BUCKETS || n_base >= N) return;
const uint b = row_bucket / (NC * BC_BUCKETS);
const uint c = (row_bucket / BC_BUCKETS) % NC;
const uint bucket = row_bucket % BC_BUCKETS;
if (c * Q + m_base >= T) return;
const uint S_BC = BC_BUCKETS / G;
const uint g = bucket / S_BC;
const uint s_idx = bucket % S_BC;
const uint ratio = H / G;
const uint rh_begin = (s_idx * ratio) / S_BC;
const uint rh_end = ((s_idx + 1) * ratio) / S_BC;
const bool is_leader = (s_idx == 0);
const uint sg_m = sg / 2, sg_n = sg % 2;
const uint m0 = m_base + sg_m * 16, n0_out = n_base + sg_n * 16;
const uint q_valid = min(Q, T - c * Q);
const uint t_end = c * Q + q_valid - 1;
const int prev_seq = HAS_SEQ ? (c > 0 ? Seq[b * T + c * Q - 1] : 0) : 0;
const int last_seq = HAS_SEQ ? Seq[b * T + t_end] : 0;
threadgroup float A_tile[32 * 16];
threadgroup float B_tile[16 * 32];
threadgroup float* s_top = A_tile + sg * 128;
threadgroup float* s_bot = B_tile + sg * 128;

{
    float db_acc[8];
    for (uint sub = 0; sub < 4; ++sub) {
        uint sub_i0 = m0 + (sub / 2) * 8, sub_n0 = n0_out + (sub % 2) * 8;
        for (uint k = 0; k < 2; ++k) {
            uint e = lane + k * 32;
            uint i = sub_i0 + e / 8, n = sub_n0 + e % 8, t = c * Q + i;
            uint r_idx = sub * 2 + k;
            db_acc[r_idx] = (is_leader && i < q_valid && n < N)
                ? DBLocal[((b * T + t) * G + g) * N + n]
                : 0.0f;
        }
    }
    const uint i_block_last = min(m_base + 31, q_valid - 1);
    const bool any_b_carry = !HAS_SEQ || (Seq[b * T + c * Q + i_block_last] == last_seq);
    for (uint rh = rh_begin; rh < rh_end; ++rh) {
        const uint h = g * ratio + rh;
        const uint row = (b * NC + c) * H + h;
        if (any_b_carry) {
            simdgroup_float8x8 dbt00 = make_filled_simdgroup_matrix<float, 8>(0.0f);
            simdgroup_float8x8 dbt01 = make_filled_simdgroup_matrix<float, 8>(0.0f);
            simdgroup_float8x8 dbt10 = make_filled_simdgroup_matrix<float, 8>(0.0f);
            simdgroup_float8x8 dbt11 = make_filled_simdgroup_matrix<float, 8>(0.0f);
            for (uint p0 = 0; p0 < P; p0 += 16) {
                for (uint e = tid; e < 512; e += 128) {
                    uint mi = e / 16, ki = e % 16;
                    uint i = m_base + mi, ti = c * Q + i;
                    A_tile[mi * 16 + ki] = (i < q_valid && p0 + ki < P)
                        ? ssd_mul(Delta[(b * T + ti) * H + h], float(X[((b * T + ti) * H + h) * P + p0 + ki])) : 0.0f;
                }
                for (uint e = tid; e < 512; e += 128) {
                    uint ki = e / 32, ni = e % 32;
                    uint p = p0 + ki, n = n_base + ni;
                    B_tile[ki * 32 + ni] = (p < P && n < N)
                        ? DStates[(row * P + p) * N + n] : 0.0f;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                {
                    simdgroup_float8x8 a0, a1, b0, b1;
                    simdgroup_load(a0, A_tile + (sg_m * 16 + 0) * 16 + 0, 16);
                    simdgroup_load(a1, A_tile + (sg_m * 16 + 8) * 16 + 0, 16);
                    simdgroup_load(b0, B_tile + 0 * 32 + sg_n * 16 + 0, 32);
                    simdgroup_load(b1, B_tile + 0 * 32 + sg_n * 16 + 8, 32);
                    simdgroup_multiply_accumulate(dbt00, a0, b0, dbt00);
                    simdgroup_multiply_accumulate(dbt01, a0, b1, dbt01);
                    simdgroup_multiply_accumulate(dbt10, a1, b0, dbt10);
                    simdgroup_multiply_accumulate(dbt11, a1, b1, dbt11);
                }
                if (p0 + 8 < P) {
                    simdgroup_float8x8 a0, a1, b0, b1;
                    simdgroup_load(a0, A_tile + (sg_m * 16 + 0) * 16 + 8, 16);
                    simdgroup_load(a1, A_tile + (sg_m * 16 + 8) * 16 + 8, 16);
                    simdgroup_load(b0, B_tile + 8 * 32 + sg_n * 16 + 0, 32);
                    simdgroup_load(b1, B_tile + 8 * 32 + sg_n * 16 + 8, 32);
                    simdgroup_multiply_accumulate(dbt00, a0, b0, dbt00);
                    simdgroup_multiply_accumulate(dbt01, a0, b1, dbt01);
                    simdgroup_multiply_accumulate(dbt10, a1, b0, dbt10);
                    simdgroup_multiply_accumulate(dbt11, a1, b1, dbt11);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            simdgroup_store(dbt00, s_top + 0, 8);
            simdgroup_store(dbt01, s_top + 64, 8);
            simdgroup_store(dbt10, s_bot + 0, 8);
            simdgroup_store(dbt11, s_bot + 64, 8);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint sub = 0; sub < 4; ++sub) {
            uint sub_i0 = m0 + (sub / 2) * 8, sub_n0 = n0_out + (sub % 2) * 8;
            threadgroup const float* db_car_tg = (sub < 2 ? s_top : s_bot) + (sub % 2) * 64;
            for (uint k = 0; k < 2; ++k) {
                uint e = lane + k * 32;
                uint i = sub_i0 + e / 8, n = sub_n0 + e % 8, t = c * Q + i;
                if (i < q_valid && n < N) {
                    bool keep_b = any_b_carry && (!HAS_SEQ || (Seq[b * T + t] == last_seq));
                    float seg_dec = keep_b ? ssd_segment_decay(Delta, Prefix, A, row, b, h, i, Q - 1) : 0.0f;
                    if (keep_b) {
                        db_acc[sub * 2 + k] += db_car_tg[e] * seg_dec;
                    }
                    if (SAVE_PRE_GATE && e % 8 == 0) {
                        float bv = 0.0f, be = 0.0f;
                        if (keep_b) {
                            for (uint j = 0; j < 8 && n + j < N; ++j) {
                                ssd_kahan(bv, be, db_car_tg[e + j] * float(B[((b * T + t) * G + g) * N + n + j]));
                            }
                        }
                        BoundaryB[((b * T + t) * H + h) * ((N + 7) / 8) + sub_n0 / 8] = keep_b ? bv * seg_dec : 0.0f;
                    }
                }
            }
        }
        if (any_b_carry) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    for (uint sub = 0; sub < 4; ++sub) {
        uint sub_i0 = m0 + (sub / 2) * 8, sub_n0 = n0_out + (sub % 2) * 8;
        for (uint k = 0; k < 2; ++k) {
            uint e = lane + k * 32;
            uint i = sub_i0 + e / 8, n = sub_n0 + e % 8, t = c * Q + i;
            if (i < q_valid && n < N) {
                DBHeads[((b * T + t) * BC_BUCKETS + bucket) * N + n] = db_acc[sub * 2 + k];
            }
        }
    }
}

{
    float dc_acc[8];
    for (uint sub = 0; sub < 4; ++sub) {
        uint sub_i0 = m0 + (sub / 2) * 8, sub_n0 = n0_out + (sub % 2) * 8;
        for (uint k = 0; k < 2; ++k) {
            uint e = lane + k * 32;
            uint i = sub_i0 + e / 8, n = sub_n0 + e % 8, t = c * Q + i;
            uint r_idx = sub * 2 + k;
            dc_acc[r_idx] = (is_leader && i < q_valid && n < N)
                ? DCLocal[((b * T + t) * G + g) * N + n]
                : 0.0f;
        }
    }
    const bool any_c_carry = !HAS_SEQ || (Seq[b * T + c * Q + m_base] == prev_seq);
    for (uint rh = rh_begin; rh < rh_end; ++rh) {
        const uint h = g * ratio + rh;
        const uint row = (b * NC + c) * H + h;
        if (any_c_carry) {
            simdgroup_float8x8 dch00 = make_filled_simdgroup_matrix<float, 8>(0.0f);
            simdgroup_float8x8 dch01 = make_filled_simdgroup_matrix<float, 8>(0.0f);
            simdgroup_float8x8 dch10 = make_filled_simdgroup_matrix<float, 8>(0.0f);
            simdgroup_float8x8 dch11 = make_filled_simdgroup_matrix<float, 8>(0.0f);
            for (uint p0 = 0; p0 < P; p0 += 16) {
                for (uint e = tid; e < 512; e += 128) {
                    uint mi = e / 16, ki = e % 16;
                    uint i = m_base + mi, ti = c * Q + i;
                    A_tile[mi * 16 + ki] = (i < q_valid && p0 + ki < P)
                        ? EffectiveDY[((b * T + ti) * H + h) * P + p0 + ki] : 0.0f;
                }
                for (uint e = tid; e < 512; e += 128) {
                    uint ki = e / 32, ni = e % 32;
                    uint p = p0 + ki, n = n_base + ni;
                    B_tile[ki * 32 + ni] = (p < P && n < N)
                        ? Checkpoints[((b * K + c) * H * P + h * P + p) * N + n] : 0.0f;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                {
                    simdgroup_float8x8 a0, a1, b0, b1;
                    simdgroup_load(a0, A_tile + (sg_m * 16 + 0) * 16 + 0, 16);
                    simdgroup_load(a1, A_tile + (sg_m * 16 + 8) * 16 + 0, 16);
                    simdgroup_load(b0, B_tile + 0 * 32 + sg_n * 16 + 0, 32);
                    simdgroup_load(b1, B_tile + 0 * 32 + sg_n * 16 + 8, 32);
                    simdgroup_multiply_accumulate(dch00, a0, b0, dch00);
                    simdgroup_multiply_accumulate(dch01, a0, b1, dch01);
                    simdgroup_multiply_accumulate(dch10, a1, b0, dch10);
                    simdgroup_multiply_accumulate(dch11, a1, b1, dch11);
                }
                if (p0 + 8 < P) {
                    simdgroup_float8x8 a0, a1, b0, b1;
                    simdgroup_load(a0, A_tile + (sg_m * 16 + 0) * 16 + 8, 16);
                    simdgroup_load(a1, A_tile + (sg_m * 16 + 8) * 16 + 8, 16);
                    simdgroup_load(b0, B_tile + 8 * 32 + sg_n * 16 + 0, 32);
                    simdgroup_load(b1, B_tile + 8 * 32 + sg_n * 16 + 8, 32);
                    simdgroup_multiply_accumulate(dch00, a0, b0, dch00);
                    simdgroup_multiply_accumulate(dch01, a0, b1, dch01);
                    simdgroup_multiply_accumulate(dch10, a1, b0, dch10);
                    simdgroup_multiply_accumulate(dch11, a1, b1, dch11);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            simdgroup_store(dch00, s_top + 0, 8);
            simdgroup_store(dch01, s_top + 64, 8);
            simdgroup_store(dch10, s_bot + 0, 8);
            simdgroup_store(dch11, s_bot + 64, 8);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint sub = 0; sub < 4; ++sub) {
            uint sub_i0 = m0 + (sub / 2) * 8, sub_n0 = n0_out + (sub % 2) * 8;
            threadgroup const float* dc_car_tg = (sub < 2 ? s_top : s_bot) + (sub % 2) * 64;
            for (uint k = 0; k < 2; ++k) {
                uint e = lane + k * 32;
                uint i = sub_i0 + e / 8, n = sub_n0 + e % 8, t = c * Q + i;
                if (i < q_valid && n < N) {
                    bool keep_c = any_c_carry && (!HAS_SEQ || (Seq[b * T + t] == prev_seq));
                    float pfx_dec = keep_c ? ssd_prefix_decay(Prefix, row, i) : 0.0f;
                    if (keep_c) {
                        dc_acc[sub * 2 + k] += dc_car_tg[e] * pfx_dec;
                    }
                    if (SAVE_PRE_GATE && e % 8 == 0) {
                        float cv = 0.0f, ce = 0.0f;
                        if (keep_c) {
                            for (uint j = 0; j < 8 && n + j < N; ++j) {
                                ssd_kahan(cv, ce, dc_car_tg[e + j] * float(C[((b * T + t) * G + g) * N + n + j]));
                            }
                        }
                        BoundaryC[((b * T + t) * H + h) * ((N + 7) / 8) + sub_n0 / 8] = keep_c ? cv * pfx_dec : 0.0f;
                    }
                }
            }
        }
        if (any_c_carry) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    for (uint sub = 0; sub < 4; ++sub) {
        uint sub_i0 = m0 + (sub / 2) * 8, sub_n0 = n0_out + (sub % 2) * 8;
        for (uint k = 0; k < 2; ++k) {
            uint e = lane + k * 32;
            uint i = sub_i0 + e / 8, n = sub_n0 + e % 8, t = c * Q + i;
            if (i < q_valid && n < N) {
                DCHeads[((b * T + t) * BC_BUCKETS + bucket) * N + n] = dc_acc[sub * 2 + k];
            }
        }
    }
}
