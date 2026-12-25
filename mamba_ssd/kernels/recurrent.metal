const uint lane = thread_position_in_grid.x;
const uint p = thread_position_in_grid.y;
const uint bh = thread_position_in_grid.z;
if (p >= P || bh >= BS * H) return;
const uint b = bh / H, h = bh % H, g = h / (H / G);
float state[R];
for (uint r = 0; r < R; ++r) {
    uint n = lane + 32 * r;
    state[r] = n < N ? S0[(bh * P + p) * N + n] : 0.0f;
    if (n < N) Checkpoints[((b * K) * H * P + h * P + p) * N + n] = state[r];
}
for (uint t = 0; t < T; ++t) {
    const uint xi = ((b * T + t) * H + h) * P + p;
    const uint di = (b * T + t) * H + h;
    const bool reset = HAS_SEQ && Seq[b * T + t] != (t > 0 ? Seq[b * T + t - 1] : 0);
    float raw_dt = Dt[di] + (HAS_BIAS ? Bias[h] : 0.0f);
    float delta = SOFTPLUS ? ssd_softplus(raw_dt) : raw_dt;
    delta = ssd_clamp(delta, Limits[0], Limits[1]);
    const float alpha = exp(ssd_mul(delta,A[h]));
    const float xv = float(X[xi]);
    float acc = 0.0f;
    for (uint r = 0; r < R; ++r) {
        uint n = lane + 32 * r;
        if (n < N) {
            const uint bc = ((b * T + t) * G + g) * N + n;
            state[r] = (reset ? 0.0f : alpha * state[r]) + ssd_mul(delta,xv) * float(B[bc]);
            acc += state[r] * float(C[bc]);
            if ((t + 1) % Q == 0 || t + 1 == T) {
                const uint ck = (t + Q) / Q;
                Checkpoints[((b * K + ck) * H * P + h * P + p) * N + n] = state[r];
            }
        }
    }
    acc = simd_sum(acc);
    if (lane == 0) {
        float y = acc + (D_MODE ? D[h * (D_MODE == 2 ? P : 1) + (D_MODE == 2 ? p : 0)] * xv : 0.0f);
        if (HAS_Z) { float zv = float(Z[xi]); y *= zv / (1.0f + exp(-zv)); }
        Y[xi] = y;
    }
}
for (uint r = 0; r < R; ++r) {
    uint n = lane + 32 * r;
    if (n < N) Final[(bh * P + p) * N + n] = state[r];
}
