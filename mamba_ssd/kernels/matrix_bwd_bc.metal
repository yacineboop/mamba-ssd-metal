const uint tid = thread_position_in_grid.x % 128;
const uint sg = tid / 32, lane = tid % 32;
const uint m_base = (thread_position_in_grid.x / 128) * 32;
const uint n_base = thread_position_in_grid.y * 32;
const uint row = thread_position_in_grid.z;
const uint NC = K - 1;
if (row >= BS * NC * H || n_base >= N) return;
const uint b = row / (NC * H), c = (row / H) % NC, h = row % H, g = h / (H / G);
if (c * Q + m_base >= T) return;
const uint sg_m = sg / 2, sg_n = sg % 2;
const uint m0 = m_base + sg_m * 16, n0_out = n_base + sg_n * 16;
const uint q_valid = min(Q, T - c * Q);
const uint t_end = c * Q + q_valid - 1;
const int prev_seq = HAS_SEQ ? (c > 0 ? Seq[b * T + c * Q - 1] : 0) : 0;
const int last_seq = HAS_SEQ ? Seq[b * T + t_end] : 0;
threadgroup float A_tile[32 * 17];
threadgroup float B_tile[16 * 32];
threadgroup float* s_top = A_tile + sg * 128;
threadgroup float* s_bot = B_tile + sg * 128;
threadgroup uint tg_nonfinite;

const bool db_has_reset = HAS_SEQ && (Seq[b * T + c * Q + m_base] != Seq[b * T + t_end]);
if (db_has_reset) {
    if (tid == 0) tg_nonfinite = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
float db_loc_reg[8];
{
    simdgroup_float8x8 db00 = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_float8x8 db01 = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_float8x8 db10 = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_float8x8 db11 = make_filled_simdgroup_matrix<float, 8>(0.0f);
    for (uint j0 = m_base; j0 < q_valid; j0 += 16) {
        for (uint e = tid; e < 512; e += 128) {
            uint ki = e / 32, mi = e % 32;
            uint i = m_base + mi, j = j0 + ki;
            A_tile[mi * 17 + ki] = (i < q_valid && j < q_valid)
                ? WeightedXY[(row * Q + j) * Q + i] : 0.0f;
        }
        for (uint e = tid; e < 512; e += 128) {
            uint ki = e / 32, ni = e % 32;
            uint j = j0 + ki, n = n_base + ni, tj = c * Q + j;
            float val = (j < q_valid && n < N)
                ? float(C[((b * T + tj) * G + g) * N + n]) : 0.0f;
            if (db_has_reset && !isfinite(val)) {
                tg_nonfinite = 1u;
                val = 0.0f;
            }
            B_tile[ki * 32 + ni] = val;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            simdgroup_float8x8 a0, a1, b0, b1;
            simdgroup_load(a0, A_tile + (sg_m * 16 + 0) * 17 + 0, 17);
            simdgroup_load(a1, A_tile + (sg_m * 16 + 8) * 17 + 0, 17);
            simdgroup_load(b0, B_tile + 0 * 32 + sg_n * 16 + 0, 32);
            simdgroup_load(b1, B_tile + 0 * 32 + sg_n * 16 + 8, 32);
            simdgroup_multiply_accumulate(db00, a0, b0, db00);
            simdgroup_multiply_accumulate(db01, a0, b1, db01);
            simdgroup_multiply_accumulate(db10, a1, b0, db10);
            simdgroup_multiply_accumulate(db11, a1, b1, db11);
        }
        if (j0 + 8 < q_valid) {
            simdgroup_float8x8 a0, a1, b0, b1;
            simdgroup_load(a0, A_tile + (sg_m * 16 + 0) * 17 + 8, 17);
            simdgroup_load(a1, A_tile + (sg_m * 16 + 8) * 17 + 8, 17);
            simdgroup_load(b0, B_tile + 8 * 32 + sg_n * 16 + 0, 32);
            simdgroup_load(b1, B_tile + 8 * 32 + sg_n * 16 + 8, 32);
            simdgroup_multiply_accumulate(db00, a0, b0, db00);
            simdgroup_multiply_accumulate(db01, a0, b1, db01);
            simdgroup_multiply_accumulate(db10, a1, b0, db10);
            simdgroup_multiply_accumulate(db11, a1, b1, db11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(db00, s_top + 0, 8);
    simdgroup_store(db01, s_top + 64, 8);
    simdgroup_store(db10, s_bot + 0, 8);
    simdgroup_store(db11, s_bot + 64, 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint sub = 0; sub < 4; ++sub) {
        threadgroup const float* src = (sub < 2 ? s_top : s_bot) + (sub % 2) * 64;
        db_loc_reg[sub * 2 + 0] = src[lane];
        db_loc_reg[sub * 2 + 1] = src[lane + 32];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

{
    simdgroup_float8x8 dbt00 = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_float8x8 dbt01 = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_float8x8 dbt10 = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_float8x8 dbt11 = make_filled_simdgroup_matrix<float, 8>(0.0f);
    const uint i_block_last = min(m_base + 31, q_valid - 1);
    const bool any_b_carry = !HAS_SEQ || (Seq[b * T + c * Q + i_block_last] == last_seq);
    if (any_b_carry) {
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
    }
    simdgroup_store(dbt00, s_top + 0, 8);
    simdgroup_store(dbt01, s_top + 64, 8);
    simdgroup_store(dbt10, s_bot + 0, 8);
    simdgroup_store(dbt11, s_bot + 64, 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint sub = 0; sub < 4; ++sub) {
        uint sub_i0 = m0 + (sub / 2) * 8, sub_n0 = n0_out + (sub % 2) * 8;
        threadgroup const float* db_car_tg = (sub < 2 ? s_top : s_bot) + (sub % 2) * 64;
        for (uint k = 0; k < 2; ++k) {
            uint e = lane + k * 32;
            uint i = sub_i0 + e / 8, n = sub_n0 + e % 8, t = c * Q + i;
            if (i < q_valid && n < N) {
                float db_loc = db_loc_reg[sub * 2 + k];
                if (db_has_reset && tg_nonfinite) {
                    int seq_i = Seq[b * T + t];
                    db_loc = 0.0f;
                    for (uint j = i; j < q_valid; ++j) {
                        uint tj = c * Q + j;
                        if (Seq[b * T + tj] == seq_i) {
                            db_loc += WeightedXY[(row * Q + j) * Q + i]
                                * float(C[((b * T + tj) * G + g) * N + n]);
                        }
                    }
                }
                bool keep_b = !HAS_SEQ || (Seq[b * T + t] == last_seq);
                float seg_dec = keep_b ? ssd_segment_decay(Delta, Prefix, A, row, b, h, i, Q - 1) : 0.0f;
                DBHeads[((b * T + t) * H + h) * N + n] = db_loc + (keep_b ? db_car_tg[e] * seg_dec : 0.0f);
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
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

const uint dc_j_limit = min(q_valid, m_base + 32);
const bool dc_has_reset = HAS_SEQ && (Seq[b * T + c * Q] != Seq[b * T + c * Q + dc_j_limit - 1]);
if (dc_has_reset) {
    if (tid == 0) tg_nonfinite = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
float dc_loc_reg[8];
{
    simdgroup_float8x8 dc00 = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_float8x8 dc01 = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_float8x8 dc10 = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_float8x8 dc11 = make_filled_simdgroup_matrix<float, 8>(0.0f);
    for (uint j0 = 0; j0 < dc_j_limit; j0 += 16) {
        for (uint e = tid; e < 512; e += 128) {
            uint mi = e / 16, ki = e % 16;
            uint i = m_base + mi, j = j0 + ki;
            A_tile[mi * 16 + ki] = (i < q_valid && j < q_valid)
                ? WeightedXY[(row * Q + i) * Q + j] : 0.0f;
        }
        for (uint e = tid; e < 512; e += 128) {
            uint ki = e / 32, ni = e % 32;
            uint j = j0 + ki, n = n_base + ni, tj = c * Q + j;
            float val = (j < q_valid && n < N)
                ? float(B[((b * T + tj) * G + g) * N + n]) : 0.0f;
            if (dc_has_reset && !isfinite(val)) {
                tg_nonfinite = 1u;
                val = 0.0f;
            }
            B_tile[ki * 32 + ni] = val;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            simdgroup_float8x8 a0, a1, b0, b1;
            simdgroup_load(a0, A_tile + (sg_m * 16 + 0) * 16 + 0, 16);
            simdgroup_load(a1, A_tile + (sg_m * 16 + 8) * 16 + 0, 16);
            simdgroup_load(b0, B_tile + 0 * 32 + sg_n * 16 + 0, 32);
            simdgroup_load(b1, B_tile + 0 * 32 + sg_n * 16 + 8, 32);
            simdgroup_multiply_accumulate(dc00, a0, b0, dc00);
            simdgroup_multiply_accumulate(dc01, a0, b1, dc01);
            simdgroup_multiply_accumulate(dc10, a1, b0, dc10);
            simdgroup_multiply_accumulate(dc11, a1, b1, dc11);
        }
        if (j0 + 8 < dc_j_limit) {
            simdgroup_float8x8 a0, a1, b0, b1;
            simdgroup_load(a0, A_tile + (sg_m * 16 + 0) * 16 + 8, 16);
            simdgroup_load(a1, A_tile + (sg_m * 16 + 8) * 16 + 8, 16);
            simdgroup_load(b0, B_tile + 8 * 32 + sg_n * 16 + 0, 32);
            simdgroup_load(b1, B_tile + 8 * 32 + sg_n * 16 + 8, 32);
            simdgroup_multiply_accumulate(dc00, a0, b0, dc00);
            simdgroup_multiply_accumulate(dc01, a0, b1, dc01);
            simdgroup_multiply_accumulate(dc10, a1, b0, dc10);
            simdgroup_multiply_accumulate(dc11, a1, b1, dc11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(dc00, s_top + 0, 8);
    simdgroup_store(dc01, s_top + 64, 8);
    simdgroup_store(dc10, s_bot + 0, 8);
    simdgroup_store(dc11, s_bot + 64, 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint sub = 0; sub < 4; ++sub) {
        threadgroup const float* src = (sub < 2 ? s_top : s_bot) + (sub % 2) * 64;
        dc_loc_reg[sub * 2 + 0] = src[lane];
        dc_loc_reg[sub * 2 + 1] = src[lane + 32];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

{
    simdgroup_float8x8 dch00 = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_float8x8 dch01 = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_float8x8 dch10 = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_float8x8 dch11 = make_filled_simdgroup_matrix<float, 8>(0.0f);
    const bool any_c_carry = !HAS_SEQ || (Seq[b * T + c * Q + m_base] == prev_seq);
    if (any_c_carry) {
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
    }
    simdgroup_store(dch00, s_top + 0, 8);
    simdgroup_store(dch01, s_top + 64, 8);
    simdgroup_store(dch10, s_bot + 0, 8);
    simdgroup_store(dch11, s_bot + 64, 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint sub = 0; sub < 4; ++sub) {
        uint sub_i0 = m0 + (sub / 2) * 8, sub_n0 = n0_out + (sub % 2) * 8;
        threadgroup const float* dc_car_tg = (sub < 2 ? s_top : s_bot) + (sub % 2) * 64;
        for (uint k = 0; k < 2; ++k) {
            uint e = lane + k * 32;
            uint i = sub_i0 + e / 8, n = sub_n0 + e % 8, t = c * Q + i;
            if (i < q_valid && n < N) {
                float dc_loc = dc_loc_reg[sub * 2 + k];
                if (dc_has_reset && tg_nonfinite) {
                    int seq_i = Seq[b * T + t];
                    dc_loc = 0.0f;
                    for (uint j = 0; j <= i; ++j) {
                        uint tj = c * Q + j;
                        if (Seq[b * T + tj] == seq_i) {
                            dc_loc += WeightedXY[(row * Q + i) * Q + j]
                                * float(B[((b * T + tj) * G + g) * N + n]);
                        }
                    }
                }
                bool keep_c = !HAS_SEQ || (Seq[b * T + t] == prev_seq);
                float pfx_dec = keep_c ? ssd_prefix_decay(Prefix, row, i) : 0.0f;
                DCHeads[((b * T + t) * H + h) * N + n] = dc_loc + (keep_c ? dc_car_tg[e] * pfx_dec : 0.0f);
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
}
