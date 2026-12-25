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
threadgroup float A_tile[32 * 17];
threadgroup float B_tile[16 * 32];
simdgroup_float8x8 intra00 = make_filled_simdgroup_matrix<float, 8>(0.0f);
simdgroup_float8x8 intra01 = make_filled_simdgroup_matrix<float, 8>(0.0f);
simdgroup_float8x8 intra10 = make_filled_simdgroup_matrix<float, 8>(0.0f);
simdgroup_float8x8 intra11 = make_filled_simdgroup_matrix<float, 8>(0.0f);
simdgroup_float8x8 carry00 = make_filled_simdgroup_matrix<float, 8>(0.0f);
simdgroup_float8x8 carry01 = make_filled_simdgroup_matrix<float, 8>(0.0f);
simdgroup_float8x8 carry10 = make_filled_simdgroup_matrix<float, 8>(0.0f);
simdgroup_float8x8 carry11 = make_filled_simdgroup_matrix<float, 8>(0.0f);
const uint q_valid = min(Q, T - c * Q);
const bool chunk_has_reset = HAS_SEQ && (Seq[b * T + c * Q + m_base] != Seq[b * T + c * Q + q_valid - 1]);
threadgroup uint tg_nonfinite;
if (chunk_has_reset) {
    if (tid == 0) tg_nonfinite = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
for (uint k0 = m_base; k0 < q_valid; k0 += 16) {
    for (uint e = tid; e < 512; e += 128) {
        uint ki = e / 32, mi = e % 32;
        uint i = m_base + mi, k = k0 + ki;
        bool valid = (i < q_valid && k < q_valid && k >= i
                      && (!HAS_SEQ || Seq[b * T + c * Q + i] == Seq[b * T + c * Q + k]));
        A_tile[mi * 17 + ki] = valid
            ? CB[(((b * NC + c) * G + g) * Q + k) * Q + i]
              * ssd_segment_decay(Delta, Prefix, A, row, b, h, i, k) : 0.0f;
    }
    for (uint e = tid; e < 512; e += 128) {
        uint ki = e / 32, pi = e % 32;
        uint k = k0 + ki, p = p_base + pi, tk = c * Q + k;
        float val = (k < q_valid && p < P)
            ? EffectiveDY[((b * T + tk) * H + h) * P + p] : 0.0f;
        if (chunk_has_reset && !isfinite(val)) {
            tg_nonfinite = 1u;
            val = 0.0f;
        }
        B_tile[ki * 32 + pi] = val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        simdgroup_float8x8 a0, a1, b0, b1;
        simdgroup_load(a0, A_tile + (sg_m * 16 + 0) * 17 + 0, 17);
        simdgroup_load(a1, A_tile + (sg_m * 16 + 8) * 17 + 0, 17);
        simdgroup_load(b0, B_tile + 0 * 32 + sg_n * 16 + 0, 32);
        simdgroup_load(b1, B_tile + 0 * 32 + sg_n * 16 + 8, 32);
        simdgroup_multiply_accumulate(intra00, a0, b0, intra00);
        simdgroup_multiply_accumulate(intra01, a0, b1, intra01);
        simdgroup_multiply_accumulate(intra10, a1, b0, intra10);
        simdgroup_multiply_accumulate(intra11, a1, b1, intra11);
    }
    if (k0 + 8 < q_valid) {
        simdgroup_float8x8 a0, a1, b0, b1;
        simdgroup_load(a0, A_tile + (sg_m * 16 + 0) * 17 + 8, 17);
        simdgroup_load(a1, A_tile + (sg_m * 16 + 8) * 17 + 8, 17);
        simdgroup_load(b0, B_tile + 8 * 32 + sg_n * 16 + 0, 32);
        simdgroup_load(b1, B_tile + 8 * 32 + sg_n * 16 + 8, 32);
        simdgroup_multiply_accumulate(intra00, a0, b0, intra00);
        simdgroup_multiply_accumulate(intra01, a0, b1, intra01);
        simdgroup_multiply_accumulate(intra10, a1, b0, intra10);
        simdgroup_multiply_accumulate(intra11, a1, b1, intra11);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
const uint t_end = c * Q + q_valid - 1;
const int last_seq = HAS_SEQ ? Seq[b * T + t_end] : 0;
const uint i_block_last = min(m_base + 31, q_valid - 1);
const bool any_carry = !HAS_SEQ || (Seq[b * T + c * Q + i_block_last] == last_seq);
if (any_carry) {
    for (uint n0 = 0; n0 < N; n0 += 16) {
        for (uint e = tid; e < 512; e += 128) {
            uint mi = e / 16, ki = e % 16;
            uint i = m_base + mi, ti = c * Q + i;
            A_tile[mi * 16 + ki] = (i < q_valid && n0 + ki < N)
                ? float(B[((b * T + ti) * G + g) * N + n0 + ki]) : 0.0f;
        }
        for (uint e = tid; e < 512; e += 128) {
            uint pi = e / 16, ki = e % 16;
            uint p = p_base + pi;
            B_tile[ki * 32 + pi] = (p < P && n0 + ki < N)
                ? DStates[(row * P + p) * N + n0 + ki] : 0.0f;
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
simdgroup_store(intra00, s_top + 0, 8);
simdgroup_store(intra01, s_top + 64, 8);
simdgroup_store(intra10, s_bot + 0, 8);
simdgroup_store(intra11, s_bot + 64, 8);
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
            float intra_val = d_reg[sub * 2 + k];
            if (chunk_has_reset && tg_nonfinite) {
                int seq_i = Seq[b * T + t];
                intra_val = 0.0f;
                for (uint kk = i; kk < q_valid; ++kk) {
                    uint tk = c * Q + kk;
                    if (Seq[b * T + tk] == seq_i) {
                        float a_ik = CB[(((b * NC + c) * G + g) * Q + kk) * Q + i]
                            * ssd_segment_decay(Delta, Prefix, A, row, b, h, i, kk);
                        intra_val += a_ik * EffectiveDY[((b * T + tk) * H + h) * P + p];
                    }
                }
            }
            bool keep_carry = !HAS_SEQ || (Seq[b * T + t] == last_seq);
            float acc_val = intra_val
                + (keep_carry ? ssd_segment_decay(Delta, Prefix, A, row, b, h, i, Q - 1) * c_src[e] : 0.0f);
            Acc[xi] = acc_val;
            float dx_val = ssd_mul(Delta[(b * T + t) * H + h], acc_val);
            if (D_MODE) dx_val = ssd_add(dx_val, EffectiveDY[xi] * D[h * (D_MODE == 2 ? P : 1) + (D_MODE == 2 ? p : 0)]);
            DX[xi] = dx_val;
        }
    }
}
