const uint tid = thread_position_in_grid.x % 128;
const uint sg = tid / 32, lane = tid % 32;
const uint m_base = (thread_position_in_grid.x / 128) * 32;
const uint n_base = thread_position_in_grid.y * 32;
const uint row = thread_position_in_grid.z;
const uint NC = K - 1;
if (row >= BS * NC * G || n_base >= N) return;
const uint b = row / (NC * G), c = (row / G) % NC, g = row % G;
if (c * Q + m_base >= T) return;
const uint sg_m = sg / 2, sg_n = sg % 2;
const uint m0 = m_base + sg_m * 16, n0_out = n_base + sg_n * 16;
const uint q_valid = min(Q, T - c * Q);
const uint t_end = c * Q + q_valid - 1;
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
                ? DCB[(row * Q + j) * Q + i] : 0.0f;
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
        uint sub_i0 = m0 + (sub / 2) * 8, sub_n0 = n0_out + (sub % 2) * 8;
        threadgroup const float* src = (sub < 2 ? s_top : s_bot) + (sub % 2) * 64;
        for (uint k = 0; k < 2; ++k) {
            uint e = lane + k * 32;
            uint i = sub_i0 + e / 8, n = sub_n0 + e % 8, t = c * Q + i;
            if (i < q_valid && n < N) {
                float db_loc = src[e];
                if (db_has_reset && tg_nonfinite) {
                    int seq_i = Seq[b * T + t];
                    db_loc = 0.0f;
                    for (uint j = i; j < q_valid; ++j) {
                        uint tj = c * Q + j;
                        if (Seq[b * T + tj] == seq_i) {
                            db_loc += DCB[(row * Q + j) * Q + i]
                                * float(C[((b * T + tj) * G + g) * N + n]);
                        }
                    }
                }
                DBLocal[((b * T + t) * G + g) * N + n] = db_loc;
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
                ? DCB[(row * Q + i) * Q + j] : 0.0f;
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
        uint sub_i0 = m0 + (sub / 2) * 8, sub_n0 = n0_out + (sub % 2) * 8;
        threadgroup const float* src = (sub < 2 ? s_top : s_bot) + (sub % 2) * 64;
        for (uint k = 0; k < 2; ++k) {
            uint e = lane + k * 32;
            uint i = sub_i0 + e / 8, n = sub_n0 + e % 8, t = c * Q + i;
            if (i < q_valid && n < N) {
                float dc_loc = src[e];
                if (dc_has_reset && tg_nonfinite) {
                    int seq_i = Seq[b * T + t];
                    dc_loc = 0.0f;
                    for (uint j = 0; j <= i; ++j) {
                        uint tj = c * Q + j;
                        if (Seq[b * T + tj] == seq_i) {
                            dc_loc += DCB[(row * Q + i) * Q + j]
                                * float(B[((b * T + tj) * G + g) * N + n]);
                        }
                    }
                }
                DCLocal[((b * T + t) * G + g) * N + n] = dc_loc;
            }
        }
    }
}
