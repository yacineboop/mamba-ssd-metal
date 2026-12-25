const uint lane = thread_position_in_grid.x;
const uint p = thread_position_in_grid.y;
const uint bh = thread_position_in_grid.z;
if (p >= P || bh >= BS * H) return;
const uint NC = K - 1;
const uint b = bh / H, h = bh % H;
float adj[R];
for (uint r = 0; r < R; ++r) {
    uint n = lane + 32 * r;
    adj[r] = n < N ? DS[(bh * P + p) * N + n] : 0.0f;
}
for (int c = int(NC) - 1; c >= 0; --c) {
    uint cu = uint(c);
    uint row = (b * NC + cu) * H + h;
    for (uint r = 0; r < R; ++r) {
        uint n = lane + 32 * r;
        if (n < N) DStates[(row * P + p) * N + n] = adj[r];
    }
    uint t_end = min((cu + 1) * Q, T) - 1;
    int prev_seq = HAS_SEQ ? (cu > 0 ? Seq[b * T + cu * Q - 1] : 0) : 0;
    bool keep = !HAS_SEQ || (Seq[b * T + t_end] == prev_seq);
    float alpha1 = 0.0f, alpha2 = 1.0f;
    if (keep) {
        uint p_idx = row * Q + (Q - 1);
        float high = Prefix[p_idx], err = Prefix[BS * NC * H * Q + p_idx];
        if (isfinite(high) && high < -80.0f) {
            float h1 = high * 0.5f;
            float corr = exp(-err);
            alpha1 = exp(h1);
            alpha2 = (isfinite(corr) && corr != 0.0f) ? exp(high - h1) * corr : exp((high - h1) - err);
        } else {
            alpha1 = ssd_prefix_decay(Prefix, row, Q - 1);
        }
    }
    for (uint r = 0; r < R; ++r) {
        uint n = lane + 32 * r;
        if (n < N) {
            float decayed = keep ? (adj[r] * alpha1) * alpha2 : 0.0f;
            adj[r] = decayed + DStatesLocal[(row * P + p) * N + n];
        }
    }
}
for (uint r = 0; r < R; ++r) {
    uint n = lane + 32 * r;
    if (n < N) DS0[(bh * P + p) * N + n] = adj[r];
}
