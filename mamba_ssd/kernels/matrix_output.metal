const uint tid = thread_position_in_grid.x % 128;
const uint sg = tid / 32, lane = tid % 32;
const uint m_base = (thread_position_in_grid.x / 128) * 32;
const uint p_base = thread_position_in_grid.y * 32;
const uint row = thread_position_in_grid.z;
const uint NC = K - 1;
if (row >= BS * NC * H || p_base >= P) return;
const uint b = row / (NC * H), c = (row / H) % NC, h = row % H, g = h / (H / G);
if (c * Q + m_base >= T) return;
const uint sg_m = sg / 2, sg_n = sg % 2;
threadgroup float A_tile[32 * 16];
threadgroup float B_tile[16 * 32];
simdgroup_float8x8 diag00 = make_filled_simdgroup_matrix<float, 8>(0.0f);
simdgroup_float8x8 diag01 = make_filled_simdgroup_matrix<float, 8>(0.0f);
simdgroup_float8x8 diag10 = make_filled_simdgroup_matrix<float, 8>(0.0f);
simdgroup_float8x8 diag11 = make_filled_simdgroup_matrix<float, 8>(0.0f);
simdgroup_float8x8 carry00 = make_filled_simdgroup_matrix<float, 8>(0.0f);
simdgroup_float8x8 carry01 = make_filled_simdgroup_matrix<float, 8>(0.0f);
simdgroup_float8x8 carry10 = make_filled_simdgroup_matrix<float, 8>(0.0f);
simdgroup_float8x8 carry11 = make_filled_simdgroup_matrix<float, 8>(0.0f);
const uint q_valid = min(Q, T - c * Q);
const uint j_limit = min(q_valid, m_base + 32);
const bool chunk_has_reset = HAS_SEQ && (Seq[b * T + c * Q] != Seq[b * T + c * Q + j_limit - 1]);
threadgroup uint tg_nonfinite;
if (chunk_has_reset) {
    if (tid == 0) tg_nonfinite = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
for (uint j0 = 0; j0 < j_limit; j0 += 16) {
    for (uint e = tid; e < 512; e += 128) {
        uint mi = e / 16, ki = e % 16;
        uint i = m_base + mi, j = j0 + ki;
        bool valid = (i < q_valid && j < q_valid && j <= i
                      && (!HAS_SEQ || Seq[b * T + c * Q + i] == Seq[b * T + c * Q + j]));
        A_tile[mi * 16 + ki] = valid
            ? CB[(((b * NC + c) * G + g) * Q + i) * Q + j]
              * ssd_segment_decay(Delta, Prefix, A, row, b, h, j, i) : 0.0f;
    }
    for (uint e = tid; e < 512; e += 128) {
        uint ki = e / 32, pi = e % 32;
        uint j = j0 + ki, p = p_base + pi, tj = c * Q + j;
        float val = (j < q_valid && p < P)
            ? ssd_mul(DISCRETE_DRIVE ? 1.0f : Delta[(b * T + tj) * H + h],
                      float(X[((b * T + tj) * H + h) * P + p])) : 0.0f;
        if (chunk_has_reset && !isfinite(val)) {
            tg_nonfinite = 1u;
            val = 0.0f;
        }
        B_tile[ki * 32 + pi] = val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        simdgroup_float8x8 a0, a1, b0, b1;
        simdgroup_load(a0, A_tile + (sg_m * 16 + 0) * 16 + 0, 16);
        simdgroup_load(a1, A_tile + (sg_m * 16 + 8) * 16 + 0, 16);
        simdgroup_load(b0, B_tile + 0 * 32 + sg_n * 16 + 0, 32);
        simdgroup_load(b1, B_tile + 0 * 32 + sg_n * 16 + 8, 32);
        simdgroup_multiply_accumulate(diag00, a0, b0, diag00);
        simdgroup_multiply_accumulate(diag01, a0, b1, diag01);
        simdgroup_multiply_accumulate(diag10, a1, b0, diag10);
        simdgroup_multiply_accumulate(diag11, a1, b1, diag11);
    }
    if (j0 + 8 < j_limit) {
        simdgroup_float8x8 a0, a1, b0, b1;
        simdgroup_load(a0, A_tile + (sg_m * 16 + 0) * 16 + 8, 16);
        simdgroup_load(a1, A_tile + (sg_m * 16 + 8) * 16 + 8, 16);
        simdgroup_load(b0, B_tile + 8 * 32 + sg_n * 16 + 0, 32);
        simdgroup_load(b1, B_tile + 8 * 32 + sg_n * 16 + 8, 32);
        simdgroup_multiply_accumulate(diag00, a0, b0, diag00);
        simdgroup_multiply_accumulate(diag01, a0, b1, diag01);
        simdgroup_multiply_accumulate(diag10, a1, b0, diag10);
        simdgroup_multiply_accumulate(diag11, a1, b1, diag11);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
const int prev_seq = HAS_SEQ ? (c > 0 ? Seq[b * T + c * Q - 1] : 0) : 0;
const bool any_carry = !HAS_SEQ || (Seq[b * T + c * Q + m_base] == prev_seq);
if (any_carry) {
    for (uint n0 = 0; n0 < N; n0 += 16) {
        for (uint e = tid; e < 512; e += 128) {
            uint mi = e / 16, ki = e % 16;
            uint i = m_base + mi, ti = c * Q + i;
            A_tile[mi * 16 + ki] = (i < q_valid && n0 + ki < N)
                ? float(C[((b * T + ti) * G + g) * N + n0 + ki]) : 0.0f;
        }
        for (uint e = tid; e < 512; e += 128) {
            uint pi = e / 16, ki = e % 16;
            uint p = p_base + pi;
            B_tile[ki * 32 + pi] = (p < P && n0 + ki < N)
                ? Checkpoints[((b * K + c) * H * P + h * P + p) * N + n0 + ki] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            simdgroup_float8x8 a0, a1, b0, b1;
            simdgroup_load(a0, A_tile + (sg_m * 16 + 0) * 16 + 0, 16);
            simdgroup_load(a1, A_tile + (sg_m * 16 + 8) * 16 + 0, 16);
            simdgroup_load(b0, B_tile + 0 * 32 + sg_n * 16 + 0, 32);
            simdgroup_load(b1, B_tile + 0 * 32 + sg_n * 16 + 8, 32);
            simdgroup_multiply_accumulate(carry00, a0, b0, carry00);
            simdgroup_multiply_accumulate(carry01, a0, b1, carry01);
            simdgroup_multiply_accumulate(carry10, a1, b0, carry10);
            simdgroup_multiply_accumulate(carry11, a1, b1, carry11);
        }
        if (n0 + 8 < N) {
            simdgroup_float8x8 a0, a1, b0, b1;
            simdgroup_load(a0, A_tile + (sg_m * 16 + 0) * 16 + 8, 16);
            simdgroup_load(a1, A_tile + (sg_m * 16 + 8) * 16 + 8, 16);
            simdgroup_load(b0, B_tile + 8 * 32 + sg_n * 16 + 0, 32);
            simdgroup_load(b1, B_tile + 8 * 32 + sg_n * 16 + 8, 32);
            simdgroup_multiply_accumulate(carry00, a0, b0, carry00);
            simdgroup_multiply_accumulate(carry01, a0, b1, carry01);
            simdgroup_multiply_accumulate(carry10, a1, b0, carry10);
            simdgroup_multiply_accumulate(carry11, a1, b1, carry11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
threadgroup float* s_top = A_tile + sg * 128;
threadgroup float* s_bot = B_tile + sg * 128;
simdgroup_store(diag00, s_top + 0, 8);
simdgroup_store(diag01, s_top + 64, 8);
simdgroup_store(diag10, s_bot + 0, 8);
simdgroup_store(diag11, s_bot + 64, 8);
threadgroup_barrier(mem_flags::mem_threadgroup);
float d_reg[8];
for (uint sub = 0; sub < 4; ++sub) {
    threadgroup const float* src = (sub < 2 ? s_top : s_bot) + (sub % 2) * 64;
    d_reg[sub * 2 + 0] = src[lane];
    d_reg[sub * 2 + 1] = src[lane + 32];
}
threadgroup_barrier(mem_flags::mem_threadgroup);
simdgroup_store(carry00, s_top + 0, 8);
simdgroup_store(carry01, s_top + 64, 8);
simdgroup_store(carry10, s_bot + 0, 8);
simdgroup_store(carry11, s_bot + 64, 8);
threadgroup_barrier(mem_flags::mem_threadgroup);
const uint m0 = m_base + sg_m * 16, p0 = p_base + sg_n * 16;
for (uint sub = 0; sub < 4; ++sub) {
    uint sub_m = m0 + (sub / 2) * 8, sub_p = p0 + (sub % 2) * 8;
    threadgroup const float* c_src = (sub < 2 ? s_top : s_bot) + (sub % 2) * 64;
    for (uint k = 0; k < 2; ++k) {
        uint e = lane + k * 32;
        uint i = sub_m + e / 8, p = sub_p + e % 8, t = c * Q + i;
        if (i < q_valid && p < P) {
            uint xi = ((b * T + t) * H + h) * P + p;
            float diag_val = d_reg[sub * 2 + k];
            if (chunk_has_reset && tg_nonfinite) {
                int seq_i = Seq[b * T + t];
                diag_val = 0.0f;
                for (uint j = 0; j <= i; ++j) {
                    uint tj = c * Q + j;
                    if (Seq[b * T + tj] == seq_i) {
                        float a_ij = CB[(((b * NC + c) * G + g) * Q + i) * Q + j]
                            * ssd_segment_decay(Delta, Prefix, A, row, b, h, j, i);
                        float b_jp = ssd_mul(DISCRETE_DRIVE ? 1.0f : Delta[(b * T + tj) * H + h],
                                             float(X[((b * T + tj) * H + h) * P + p]));
                        diag_val += a_ij * b_jp;
                    }
                }
            }
            bool keep_carry = !HAS_SEQ || (Seq[b * T + t] == prev_seq);
            float y = diag_val + (keep_carry ? ssd_prefix_decay(Prefix, row, i) * c_src[e] : 0.0f);
            if (D_MODE) y += D[h * (D_MODE == 2 ? P : 1) + (D_MODE == 2 ? p : 0)] * float(X[xi]);
            if (SAVE_PRE_GATE) PreGate[xi] = y;
            if (HAS_Z) { float z = float(Z[xi]); y *= z / (1.0f + exp(-z)); }
            Y[xi] = y;
        }
    }
}
