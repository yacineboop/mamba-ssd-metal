const uint lane = thread_position_in_grid.x;
const uint p = thread_position_in_grid.y;
const uint bh = thread_position_in_grid.z;
if (p >= P || bh >= BS * H) return;
const uint b = bh / H, h = bh % H, g = h / (H / G);
const uint xi = bh * P + p;
const bool reset = HAS_SEQ && Seq[b] != 0;
float raw_dt = float(Dt[bh]) + (HAS_BIAS ? Bias[h] : 0.0f);
float delta = SOFTPLUS ? ssd_softplus(raw_dt) : raw_dt;
delta = ssd_clamp(delta, Limits[0], Limits[1]);
const float alpha = exp(ssd_mul(delta, A[h]));
const float xv = float(X[xi]);
const float drive = ssd_mul(delta, xv);
float acc = 0.0f;
const uint s_base = (bh * P + p) * N;
const uint bc_base = (b * G + g) * N;
for (uint r = 0; r < R; ++r) {
    uint n = lane + 32 * r;
    if (n < N) {
        float prev = reset ? 0.0f : S0[s_base + n];
        float s = alpha * prev + drive * float(B[bc_base + n]);
        Final[s_base + n] = s;
        acc += s * float(C[bc_base + n]);
    }
}
acc = simd_sum(acc);
if (lane == 0) {
    float y = acc + (D_MODE ? D[h * (D_MODE == 2 ? P : 1) + (D_MODE == 2 ? p : 0)] * xv : 0.0f);
    if (HAS_Z) { float zv = float(Z[xi]); y *= zv / (1.0f + exp(-zv)); }
    Y[xi] = y;
}
