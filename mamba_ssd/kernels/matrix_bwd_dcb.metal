const uint j = thread_position_in_grid.x;
const uint i = thread_position_in_grid.y;
const uint group_row = thread_position_in_grid.z;
const uint NC = K - 1;
if (j >= Q || i >= Q || group_row >= BS * NC * G) return;
const uint b = group_row / (NC * G), c = (group_row / G) % NC, g = group_row % G;
const uint q_valid = min(Q, T - c * Q);
if (j > i || i >= q_valid) {
    DCB[(group_row * Q + i) * Q + j] = 0.0f;
    return;
}
const uint ratio = H / G;
const uint base_h = (b * NC + c) * H + g * ratio;
float sum = 0.0f, err = 0.0f;
for (uint rh = 0; rh < ratio; ++rh) {
    ssd_kahan(sum, err, WeightedXY[((base_h + rh) * Q + i) * Q + j]);
}
DCB[(group_row * Q + i) * Q + j] = sum;
