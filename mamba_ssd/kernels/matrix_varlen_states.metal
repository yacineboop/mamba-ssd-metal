const uint lane = thread_position_in_grid.x;
const uint p = thread_position_in_grid.y;
const uint sh = thread_position_in_grid.z;
const uint num_seqs = uint(NumSeqs[0]);
if (p >= P || sh >= num_seqs * H) return;
const uint s = sh / H, h = sh % H, g = h / (H / G);
const int start_raw = CuSeqlens[s], end_raw = CuSeqlens[s + 1];
const uint out_base = ((s * H + h) * P + p) * N;
if (end_raw <= start_raw) {
    const bool use_s0 = (s == 0 && start_raw == 0 && (!HAS_SEQ || (T > 0 && Seq[0] == 0)));
    for (uint r = 0; r < R; ++r) {
        uint n = lane + 32 * r;
        if (n < N) {
            VarlenStates[out_base + n] = use_s0 ? Checkpoints[(h * P + p) * N + n] : 0.0f;
        }
    }
    return;
}
const uint start_idx = uint(start_raw);
const uint end_idx = uint(end_raw);
const uint last_t = end_idx - 1;
const uint pid_c = last_t / Q;
const uint row = pid_c * H + h;
const uint last_local = last_t - pid_c * Q;
const uint start_local = (start_idx > pid_c * Q) ? (start_idx - pid_c * Q) : 0u;
const int target_seq = HAS_SEQ ? Seq[last_t] : 0;
const bool include_checkpoint = (start_idx < pid_c * Q)
    || (pid_c == 0 && start_idx == 0 && (!HAS_SEQ || Seq[0] == 0));
const bool same_as_prev = !HAS_SEQ
    || (target_seq == (pid_c > 0 ? Seq[pid_c * Q - 1] : 0));
const bool use_carry = include_checkpoint && same_as_prev;
const float carry_decay = use_carry ? ssd_prefix_decay(Prefix, row, last_local) : 0.0f;

float acc[R];
for (uint r = 0; r < R; ++r) {
    uint n = lane + 32 * r;
    acc[r] = (use_carry && n < N)
        ? Checkpoints[((pid_c * H + h) * P + p) * N + n] * carry_decay
        : 0.0f;
}
for (uint k = start_local; k <= last_local; ++k) {
    uint t = pid_c * Q + k;
    if (t >= T) break;
    if (HAS_SEQ && Seq[t] != target_seq) continue;
    float seg_decay = ssd_segment_decay(Delta, Prefix, A, row, 0, h, k, last_local);
    float drive = ssd_mul(Delta[t * H + h], float(X[(t * H + h) * P + p])) * seg_decay;
    uint bc_base = (t * G + g) * N;
    for (uint r = 0; r < R; ++r) {
        uint n = lane + 32 * r;
        if (n < N) {
            acc[r] += drive * float(B[bc_base + n]);
        }
    }
}
for (uint r = 0; r < R; ++r) {
    uint n = lane + 32 * r;
    if (n < N) {
        VarlenStates[out_base + n] = acc[r];
    }
}
