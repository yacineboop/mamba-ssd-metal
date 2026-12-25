const uint tid = thread_position_in_grid.x % 128;
const uint sg = tid / 32, lane = tid % 32;
const uint p_base = (thread_position_in_grid.x / 128) * 32;
const uint n_base = thread_position_in_grid.y * 32;
const uint row = thread_position_in_grid.z;
const uint NC = K - 1;
if (row >= BS * NC * H || p_base >= P || n_base >= N) return;
const uint b = row / (NC * H), c = (row / H) % NC, h = row % H, g = h / (H / G);
const int prev_seq = HAS_SEQ ? (c > 0 ? Seq[b * T + c * Q - 1] : 0) : 0;
const uint sg_m = sg / 2, sg_n = sg % 2;
if (HAS_SEQ && Seq[b * T + c * Q] != prev_seq) {
    const uint p0 = p_base + sg_m * 16, n0 = n_base + sg_n * 16;
    for (uint sub = 0; sub < 4; ++sub) {
        uint sub_p = p0 + (sub / 2) * 8, sub_n = n0 + (sub % 2) * 8;
        for (uint e = lane; e < 64; e += 32) {
            uint p = sub_p + e / 8, n = sub_n + e % 8;
            if (p < P && n < N) DStatesLocal[(row * P + p) * N + n] = 0.0f;
        }
    }
    return;
}
threadgroup float A_tile[32 * 16];
threadgroup float B_tile[16 * 32];
threadgroup float k_scale[16];
threadgroup uchar k_valid[16];
simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8>(0.0f);
simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8>(0.0f);
simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8>(0.0f);
simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8>(0.0f);
const uint q_valid = min(Q, T - c * Q);
for (uint i0 = 0; i0 < q_valid; i0 += 16) {
    if (HAS_SEQ && Seq[b * T + c * Q + i0] != prev_seq) break;
    if (tid < 16) {
        uint i = i0 + tid, ti = c * Q + i;
        bool valid_i = (i < q_valid && (!HAS_SEQ || Seq[b * T + ti] == prev_seq));
        k_valid[tid] = uchar(valid_i);
        k_scale[tid] = valid_i ? ssd_prefix_decay(Prefix, row, i) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < 512; e += 128) {
        uint ki = e / 32, pi = e % 32;
        uint p = p_base + pi, ti = c * Q + i0 + ki;
        A_tile[pi * 16 + ki] = (p < P && k_valid[ki])
            ? EffectiveDY[((b * T + ti) * H + h) * P + p] * k_scale[ki] : 0.0f;
    }
    for (uint e = tid; e < 512; e += 128) {
        uint ki = e / 32, ni = e % 32;
        uint n = n_base + ni, ti = c * Q + i0 + ki;
        B_tile[ki * 32 + ni] = (n < N && k_valid[ki])
            ? float(C[((b * T + ti) * G + g) * N + n]) : 0.0f;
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
    if (i0 + 8 < q_valid) {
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
const uint p0 = p_base + sg_m * 16, n0 = n_base + sg_n * 16;
for (uint sub = 0; sub < 4; ++sub) {
    uint sub_p = p0 + (sub / 2) * 8, sub_n = n0 + (sub % 2) * 8;
    threadgroup const float* src = (sub < 2 ? s_top : s_bot) + (sub % 2) * 64;
    for (uint e = lane; e < 64; e += 32) {
        uint p = sub_p + e / 8, n = sub_n + e % 8;
        if (p < P && n < N) DStatesLocal[(row * P + p) * N + n] = src[e];
    }
}
