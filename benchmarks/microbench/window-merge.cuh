#pragma once

// One block per query/head row.
// All persistent state remains FP32.

__global__ void k_window_merge(
    const float* pacc,
    const float* pm,
    const float* pl,
    const int32_t* pos0,
    int t0,
    int H,
    int chunk0,
    int window_stride,
    int window_count,
    float* state_acc,
    float* state_m,
    float* state_l) {

    constexpr int HD = 256;

    const int row = blockIdx.x;
    const int d = threadIdx.x;
    const int t = t0 + row / H;

    const int npos = *pos0 + t + 1;
    const int nc =
        (npos + kChunkCells - 1) / kChunkCells;

    const int count =
        min(window_count, nc - chunk0);

    if (count <= 0)
        return;

    const bool first = chunk0 == 0;

    const float old_m =
        first ? -INFINITY : state_m[row];

    const float old_l =
        first ? 0.f : state_l[row];

    const size_t dst = (size_t)row * HD + d;
    const size_t base = (size_t)row * window_stride;

    float M = old_m;

    for (int c = 0; c < count; ++c)
        M = fmaxf(M, pm[base + c]);

    const float old_w =
        first ? 0.f : expf(old_m - M);

    float num =
        first ? 0.f : state_acc[dst] * old_w;

    float den = old_l * old_w;

    for (int c = 0; c < count; ++c) {
        const size_t o = base + c;
        const float w = expf(pm[o] - M);

        num += w * pacc[o * HD + d];
        den += w * pl[o];
    }

    // Every thread must finish reading old state
    // before thread zero overwrites its metadata.
    __syncthreads();

    state_acc[dst] = num;

    if (d == 0) {
        state_m[row] = M;
        state_l[row] = den;
    }
}

__global__ void k_window_finish(
    const float* state_acc,
    const float* state_l,
    const float* gate,
    int t0,
    int H,
    float* out) {

    constexpr int HD = 256;

    const int row = blockIdx.x;
    const int d = threadIdx.x;
    const int t = t0 + row / H;
    const int h = row % H;

    const size_t src = (size_t)row * HD + d;

    const size_t dst =
        ((size_t)t * H + h) * HD + d;

    out[dst] =
        (state_acc[src] / state_l[row]) *
        (1.f / (1.f + expf(-gate[dst])));
}
