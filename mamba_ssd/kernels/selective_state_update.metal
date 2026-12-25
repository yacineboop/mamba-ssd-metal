const uint lane = thread_position_in_grid.x;
const uint p = thread_position_in_grid.y;
const uint bh = thread_position_in_grid.z;
if (p >= P || bh >= BS * H) return;
const uint b = bh / H, h = bh % H, g = h / (H / G);
const uint xi = bh * P + p;
const int raw_slot = HAS_BATCH_IDX ? BatchIdx[b] : int(b);
if (raw_slot < 0 || uint(raw_slot) >= CACHE_BS) {
    if (lane == 0) Y[xi] = 0.0f;
    return;
}
const uint s_b = uint(raw_slot);
const uint dt_idx = (DT_MODE == 2) ? xi : bh;
const float bias_v = (BIAS_MODE == 2) ? float(Bias[h * P + p]) : (BIAS_MODE == 1 ? float(Bias[h]) : 0.0f);
const float raw_dt = float(Dt[dt_idx]) + bias_v;
float delta = SOFTPLUS ? ssd_softplus(raw_dt) : raw_dt;
delta = ssd_clamp(delta, Limits[0], Limits[1]);

const float xv = float(X[xi]);
const float drive = ssd_mul(delta, xv);
const float alpha_head = (A_MODE == 1) ? exp(ssd_mul(delta, float(A[h]))) : 0.0f;

const uint s_base = ((s_b * H + h) * P + p) * N;
const uint bc_base = (b * G + g) * N;
float acc = 0.0f;
for (uint r = 0; r < R; ++r) {
    uint n = lane + 32 * r;
    if (n < N) {
        float prev = float(StateIn[s_base + n]);
        float alpha = (A_MODE == 1)
            ? alpha_head
            : exp(ssd_mul(delta, float(A[(h * P + p) * N + n])));
        float s = alpha * prev + drive * float(B[bc_base + n]);
        StateOut[s_base + n] = s;
        acc += s * float(C[bc_base + n]);
    }
}
acc = simd_sum(acc);
if (lane == 0) {
    float y = acc;
    if (D_MODE == 2) y += float(D[h * P + p]) * xv;
    else if (D_MODE == 1) y += float(D[h]) * xv;
    if (HAS_Z) {
        float zv = float(Z[xi]);
        y *= zv / (1.0f + exp(-zv));
    }
    Y[xi] = y;
}
