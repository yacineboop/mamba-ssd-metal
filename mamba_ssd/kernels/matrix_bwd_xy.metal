const uint tid = thread_position_in_grid.x % 128;
const uint sg = tid / 32, lane = tid % 32;
const uint m_base = (thread_position_in_grid.x / 128) * 32;
const uint n_base = thread_position_in_grid.y * 32;
const uint row = thread_position_in_grid.z;
const uint NC = K - 1;
if (row >= BS * NC * H) return;
const uint b = row / (NC * H), c = (row / H) % NC, h = row % H;
if (n_base > m_base + 31 || c * Q + m_base >= T || c * Q + n_base >= T) {
    for (uint e = tid; e < 1024; e += 128) {
        uint mi = e / 32, ni = e % 32;
        if (m_base + mi < Q && n_base + ni < Q)
            WeightedXY[(row * Q + m_base + mi) * Q + n_base + ni] = 0.0f;
    }
    return;
}
const uint sg_m = sg / 2, sg_n = sg % 2;
threadgroup float A_tile[32 * 16];
threadgroup float B_tile[16 * 32];
simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8>(0.0f);
simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8>(0.0f);
simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8>(0.0f);
simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8>(0.0f);
for (uint p0 = 0; p0 < P; p0 += 16) {
    for (uint e = tid; e < 512; e += 128) {
        uint mi = e / 16, ki = e % 16;
        uint ti = c * Q + m_base + mi;
        A_tile[mi * 16 + ki] = (m_base + mi < Q && ti < T && p0 + ki < P)
            ? EffectiveDY[((b * T + ti) * H + h) * P + p0 + ki] : 0.0f;
    }
    for (uint e = tid; e < 512; e += 128) {
        uint ni = e / 16, ki = e % 16;
        uint tj = c * Q + n_base + ni;
        B_tile[ki * 32 + ni] = (n_base + ni < Q && tj < T && p0 + ki < P)
            ? ssd_mul(Delta[(b * T + tj) * H + h], float(X[((b * T + tj) * H + h) * P + p0 + ki])) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        simdgroup_float8x8 a0, a1, b0, b1;
        simdgroup_load(a0, A_tile + (sg_m * 16 + 0) * 16 + 0, 16);
        simdgroup_load(a1, A_tile + (sg_m * 16 + 8) * 16 + 0, 16);
        simdgroup_load(b0, B_tile + 0 * 32 + sg_n * 16 + 0, 32);
        simdgroup_load(b1, B_tile + 0 * 32 + sg_n * 16 + 8, 32);
        simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
        simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
        simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
        simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
    }
    if (p0 + 8 < P) {
        simdgroup_float8x8 a0, a1, b0, b1;
        simdgroup_load(a0, A_tile + (sg_m * 16 + 0) * 16 + 8, 16);
        simdgroup_load(a1, A_tile + (sg_m * 16 + 8) * 16 + 8, 16);
        simdgroup_load(b0, B_tile + 8 * 32 + sg_n * 16 + 0, 32);
        simdgroup_load(b1, B_tile + 8 * 32 + sg_n * 16 + 8, 32);
        simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
        simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
        simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
        simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
threadgroup float* s_top = A_tile + sg * 128;
threadgroup float* s_bot = B_tile + sg * 128;
simdgroup_store(acc00, s_top + 0, 8);
simdgroup_store(acc01, s_top + 64, 8);
simdgroup_store(acc10, s_bot + 0, 8);
simdgroup_store(acc11, s_bot + 64, 8);
threadgroup_barrier(mem_flags::mem_threadgroup);
const uint m0 = m_base + sg_m * 16, n0_out = n_base + sg_n * 16;
for (uint sub = 0; sub < 4; ++sub) {
    uint sub_m = m0 + (sub / 2) * 8, sub_n = n0_out + (sub % 2) * 8;
    threadgroup const float* src = (sub < 2 ? s_top : s_bot) + (sub % 2) * 64;
    for (uint e = lane; e < 64; e += 32) {
        uint i = sub_m + e / 8, j = sub_n + e % 8;
        if (i < Q && j < Q) {
            uint ti = c * Q + i, tj = c * Q + j;
            bool valid = (j <= i && ti < T && tj < T && (!HAS_SEQ || Seq[b * T + ti] == Seq[b * T + tj]));
            WeightedXY[(row * Q + i) * Q + j] = valid
                ? src[e] * ssd_segment_decay(Delta, Prefix, A, row, b, h, j, i) : 0.0f;
        }
    }
}
