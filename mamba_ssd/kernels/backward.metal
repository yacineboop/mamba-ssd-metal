const uint lane = thread_position_in_grid.x;
const uint p = thread_position_in_grid.y;
const uint bh = thread_position_in_grid.z;
if (p >= P || bh >= BS * H) return;
const uint b = bh / H, h = bh % H, g = h / (H / G);
float adj[R], path[Q + 1][R];
for (uint r = 0; r < R; ++r) {
    uint n = lane + 32 * r;
    adj[r] = n < N ? DS[(bh * P + p) * N + n] : 0.0f;
}
for (int ck = int(K) - 2; ck >= 0; --ck) {
    const uint start = uint(ck) * Q, count = min(Q, T - start);
    for (uint r = 0; r < R; ++r) {
        uint n = lane + 32 * r;
        path[0][r] = n < N ? Checkpoints[((b * K + ck) * H * P + h * P + p) * N + n] : 0.0f;
    }
    for (uint i = 0; i < count; ++i) {
        const uint t = start + i, xi = ((b * T + t) * H + h) * P + p;
        bool reset = HAS_SEQ && Seq[b * T + t] != (t > 0 ? Seq[b * T + t - 1] : 0);
        float raw_dt = Dt[(b * T + t) * H + h] + (HAS_BIAS ? Bias[h] : 0.0f);
        float delta = SOFTPLUS ? ssd_softplus(raw_dt) : raw_dt;
        delta = ssd_clamp(delta, Limits[0], Limits[1]);
        float alpha = exp(ssd_mul(delta,A[h]));
        for (uint r = 0; r < R; ++r) {
            uint n = lane + 32 * r;
            path[i + 1][r] = n < N ? (reset ? 0.0f : alpha * path[i][r])
                + ssd_mul(delta,float(X[xi])) * float(B[((b * T + t) * G + g) * N + n]) : 0.0f;
        }
    }
    for (int i = int(count) - 1; i >= 0; --i) {
        const uint t = start + uint(i), xi = ((b * T + t) * H + h) * P + p;
        const uint di = (b * T + t) * H + h;
        bool reset = HAS_SEQ && Seq[b * T + t] != (t > 0 ? Seq[b * T + t - 1] : 0);
        float raw_dt = Dt[di] + (HAS_BIAS ? Bias[h] : 0.0f);
        float unbounded = SOFTPLUS ? ssd_softplus(raw_dt) : raw_dt;
        float delta = ssd_clamp(unbounded, Limits[0], Limits[1]), alpha = exp(ssd_mul(delta,A[h]));
        float xv = float(X[xi]), dy = DY[xi], sigmoid_z = 0.0f, zv = 0.0f;
        float effective_dy = dy;
        if (HAS_Z) {
            zv = float(Z[xi]); sigmoid_z = 1.0f / (1.0f + exp(-zv));
            effective_dy *= zv * sigmoid_z;
        }
        float dx = 0.0f, ddelta = 0.0f, da = 0.0f, pre_y = 0.0f;
        for (uint r = 0; r < R; ++r) {
            uint n = lane + 32 * r;
            if (n < N) {
                uint bc = ((b * T + t) * G + g) * N + n;
                float bv = float(B[bc]), cv = float(C[bc]);
                float previous = reset ? 0.0f : path[i][r];
                pre_y += path[i + 1][r] * cv;
                adj[r] += effective_dy * cv;
                atomic_fetch_add_explicit(&DB[bc], adj[r] * ssd_mul(delta,xv), memory_order_relaxed);
                atomic_fetch_add_explicit(&DC[bc], effective_dy * path[i + 1][r], memory_order_relaxed);
                float g_drive = adj[r] * bv;
                float g_decay = (adj[r] * previous) * alpha;
                dx += g_drive;
                ddelta += g_decay * A[h] + g_drive * xv;
                da += ssd_mul(delta,g_decay);
                adj[r] = reset ? 0.0f : adj[r] * alpha;
            }
        }
        dx = simd_sum(dx); ddelta = simd_sum(ddelta); da = simd_sum(da); pre_y = simd_sum(pre_y);
        if (lane == 0) {
            dx = ssd_mul(delta,dx);
            uint didx = h * (D_MODE == 2 ? P : 1) + (D_MODE == 2 ? p : 0);
            if (D_MODE) {
                dx = ssd_add(dx,effective_dy * D[didx]); pre_y += D[didx] * xv;
                atomic_fetch_add_explicit(&DD[didx], effective_dy * xv, memory_order_relaxed);
            }
            float derivative = ssd_in_limits(unbounded, Limits[0], Limits[1]) ? 1.0f : 0.0f;
            if (SOFTPLUS && raw_dt <= 20.0f) derivative = derivative>0.0f ? ssd_sigmoid(raw_dt) : 0.0f;
            ddelta = ssd_mul(derivative,ddelta);
            atomic_store_explicit(&DX[xi], dx, memory_order_relaxed);
            if (HAS_Z) atomic_store_explicit(&DZ[xi], dy * pre_y * sigmoid_z * (1.0f + zv * (1.0f - sigmoid_z)), memory_order_relaxed);
            atomic_fetch_add_explicit(&DDt[di], ddelta, memory_order_relaxed);
            atomic_fetch_add_explicit(&DA[h], da, memory_order_relaxed);
            if (HAS_BIAS) atomic_fetch_add_explicit(&DBias[h], ddelta, memory_order_relaxed);
        }
    }
}
for (uint r = 0; r < R; ++r) {
    uint n = lane + 32 * r;
    if (n < N) atomic_store_explicit(&DS0[(bh * P + p) * N + n], adj[r], memory_order_relaxed);
}
