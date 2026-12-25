const uint idx = thread_position_in_grid.x;

if (idx < D_DIM * N) {
    float a_sum = 0.0f, a_err = 0.0f;
    for (uint b = 0; b < BS; ++b) {
        ssd_neumaier(a_sum, a_err, DAPart[b * (D_DIM * N) + idx]);
    }
    DA[idx] = ssd_add(a_sum, a_err);

    if (B_MODE == 0) {
        float b_sum = 0.0f, b_err = 0.0f;
        for (uint b = 0; b < BS; ++b) {
            ssd_neumaier(b_sum, b_err, DBPart[b * (D_DIM * N) + idx]);
        }
        DB[idx] = ssd_add(b_sum, b_err);
    }

    if (C_MODE == 0) {
        float c_sum = 0.0f, c_err = 0.0f;
        for (uint b = 0; b < BS; ++b) {
            ssd_neumaier(c_sum, c_err, DCPart[b * (D_DIM * N) + idx]);
        }
        DC[idx] = ssd_add(c_sum, c_err);
    }
}

if (idx < D_DIM) {
    if (HAS_D) {
        float d_sum = 0.0f, d_err = 0.0f;
        for (uint b = 0; b < BS; ++b) {
            ssd_neumaier(d_sum, d_err, DDPart[b * D_DIM + idx]);
        }
        DD[idx] = ssd_add(d_sum, d_err);
    }
    if (HAS_BIAS) {
        float bi_sum = 0.0f, bi_err = 0.0f;
        for (uint b = 0; b < BS; ++b) {
            ssd_neumaier(bi_sum, bi_err, DBiasPart[b * D_DIM + idx]);
        }
        DBias[idx] = ssd_add(bi_sum, bi_err);
    }
}

const uint nl_span = N * L;
if (B_MODE == 1 && idx < BS * G_B * nl_span) {
    if (VAR_SLICED) {
        DB[idx] = DBPart[idx];
    } else {
        const uint nl = idx % nl_span;
        const uint bg = idx / nl_span;
        const uint b = bg / G_B, g = bg % G_B;
        const uint ratio = D_BUCKETS / G_B;
        const uint base_d = b * D_BUCKETS + g * ratio;
        float b_sum = 0.0f, b_err = 0.0f;
        for (uint r = 0; r < ratio; ++r) {
            ssd_neumaier(b_sum, b_err, DBPart[(base_d + r) * nl_span + nl]);
        }
        DB[idx] = ssd_add(b_sum, b_err);
    }
}

if (C_MODE == 1 && idx < BS * G_C * nl_span) {
    if (VAR_SLICED) {
        DC[idx] = DCPart[idx];
    } else {
        const uint nl = idx % nl_span;
        const uint bg = idx / nl_span;
        const uint b = bg / G_C, g = bg % G_C;
        const uint ratio = D_BUCKETS / G_C;
        const uint base_d = b * D_BUCKETS + g * ratio;
        float c_sum = 0.0f, c_err = 0.0f;
        for (uint r = 0; r < ratio; ++r) {
            ssd_neumaier(c_sum, c_err, DCPart[(base_d + r) * nl_span + nl]);
        }
        DC[idx] = ssd_add(c_sum, c_err);
    }
}
