template<int G, typename AccT = float>
__global__ void k_attn_part_turbo3_gqa_paged(
    const float* q,
    const uint8_t* const* kpages,
    const uint8_t* const* vpages,
    const int32_t* pos0,
    int t0, int H, int HKV, int ctx,
    float scale, int n_chunk,
    AccT* pacc, float* pm, float* pl,
    RowSel rs) {

    constexpr int HD = 256;
    constexpr int RB = (HD / 32) * 14;

    __shared__ float qs[G][HD];
    __shared__ float sc[G][kChunkCells];
    __shared__ float sh[kThreads];
    __shared__ float ob[HD];

    const int c = blockIdx.x;
    const int group = blockIdx.y;
    const int groups_per_token = H / G;

    const int t = t0 + group / groups_per_token;
    const int h0 = (group % groups_per_token) * G;
    const int kvh = h0 / (H / HKV);

    const int npos =
        (rs.cell ? rs.cell[t] : *pos0 + t) + 1;


    const int p0 = c * kChunkCells;
    if (p0 >= npos) return;

    const uint8_t* kc = kpages[c];
    const uint8_t* vc = vpages[c];


    const int j = threadIdx.x;

    #pragma unroll
    for (int g = 0; g < G; ++g) {
        qs[g][j] =
            q[((size_t)t * H + h0 + g) * HD + j];
    }

    __syncthreads();

    const int p = p0 + j;

    float scores[G];

    #pragma unroll
    for (int g = 0; g < G; ++g)
        scores[g] = -INFINITY;

    // K: decode each quantized value once,
    // reuse it for G independent dot products.
    if (p < npos) {

        const uint8_t* kp =
            kc + ((size_t)kvh * kChunkCells + j) * RB;

        float a[G] = {};

        for (int b = 0; b < HD / 32; ++b) {

            const uint8_t* blk = kp + b * 14;

            const float bs =
                __half2float(*(const __half*)blk);

            const uint8_t* qs3 = blk + 2;

            float part[G] = {};

            for (int v = 0; v < 32; ++v) {

                const float code =
                    (float)turbo3_code(qs3,v) - 3.5f;

                #pragma unroll
                for (int g = 0; g < G; ++g) {
                    part[g] +=
                        qs[g][b * 32 + v]
                        * code * 0.25f;
                }
            }

            #pragma unroll
            for (int g = 0; g < G; ++g)
                a[g] += part[g] * bs;
        }

        #pragma unroll
        for (int g = 0; g < G; ++g)
            scores[g] = a[g] * scale;
    }

    // Preserve the original reduction order
    // independently for each query head.

    #pragma unroll
    for (int g = 0; g < G; ++g) {

        const float m = block_max(scores[g], sh);

        const float e =
            p < npos ? expf(scores[g] - m) : 0.f;

        sc[g][j] = e;

        const float l = block_sum(e, sh);

        const size_t row =
            (size_t)(t - t0) * H + h0 + g;

        const size_t o = row * n_chunk + c;

        if (j == 0) {
            pm[o] = m;
            pl[o] = l;
        }
    }

    __syncthreads();
    const int n = min(kChunkCells, npos - p0);

    const uint8_t* vp =
        vc + (size_t)kvh * kChunkCells * RB;

    const int vb = j >> 5;
    const int vbit = 3 * (j & 31);

    const int byte =
        vb * 14 + 2 + (vbit >> 3);

    const int shift = vbit & 7;

    float acc[G] = {};

    // V: one packed read/decode,
    // G independent weighted accumulators.
    for (int k = 0; k < n; ++k) {

        const uint8_t* blk =
            vp + (size_t)k * RB;

        int code = blk[byte] >> shift;

        if (shift > 5)
            code |= blk[byte + 1] << (8 - shift);

        code &= 7;

        const float vs =
            __half2float(
                *(const __half*)(blk + vb * 14));

        const float vcode = (float)code - 3.5f;

        #pragma unroll
        for (int g = 0; g < G; ++g)
            acc[g] += sc[g][k] * vs * vcode * 0.25f;
    }

    // Keep the historical inverse Hadamard
    // and original partial-output layout.
    #pragma unroll
    for (int g = 0; g < G; ++g) {

        ob[j] = acc[g];
        fwht256_row(ob);

        const size_t row =
            (size_t)(t - t0) * H + h0 + g;

        const size_t o = row * n_chunk + c;

        q36_store_partial(pacc + o * HD + j, ob[j], pl[o]);

        // All threads must finish reading ob
        // before another head overwrites it.
        __syncthreads();
    }
}

template<int G, int R, typename AccT = float>
__global__ void k_attn_part_turbo3_tiled_fast_paged(
    const float* q,
    const uint8_t* const* kpages,
    const uint8_t* const* vpages,
    const int32_t* pos0,
    int t0, int H, int HKV, int ctx, int nt,
    float scale, int n_chunk,
    AccT* pacc, float* pm, float* pl,
    RowSel rs) {

    constexpr int HD = 256;
    constexpr int N = G * R;
    constexpr int RB = (HD / 32) * 14;

    __shared__ float qs[N][HD];
    __shared__ float sc[N][kChunkCells];
    __shared__ float sh[kThreads];
    __shared__ float ob[HD];

    const int c = blockIdx.x;
    const int group = blockIdx.y;
    const int groups_per_token = H / G;


    const int tile = group / groups_per_token;
    const int tr = tile * R;
    const int t = t0 + tr;

    const int h0 =
        (group % groups_per_token) * G;

    const int kvh = h0 / (H / HKV);

    const int valid_r = min(R, nt - tr);

    if (valid_r <= 0) return;

    // Single contiguous sequence only.
    const int first_limit = *pos0 + t + 1;
    const int npos = first_limit + valid_r - 1;

    const int p0 = c * kChunkCells;
    if (p0 >= npos) return;

    const uint8_t* kc = kpages[c];
    const uint8_t* vc = vpages[c];


    const bool full_tile =
        valid_r == R &&
        p0 + kChunkCells <= first_limit;

    const int j = threadIdx.x;

    #pragma unroll
    for (int g = 0; g < N; ++g) {
        const int r = g / G;
        const int h = h0 + g % G;

        qs[g][j] = r < valid_r
            ? q[((size_t)(t+r)*H+h)*HD+j]
            : 0.f;
    }

    __syncthreads();

    const int p = p0 + j;

    float scores[N];

    #pragma unroll
    for (int g = 0; g < N; ++g)
        scores[g] = -INFINITY;

    // K: decode each quantized value once,
    // reuse it for G independent dot products.
    if (p < npos) {

        const uint8_t* kp =
            kc + ((size_t)kvh * kChunkCells + j) * RB;

        float a[N] = {};

        for (int b = 0; b < HD / 32; ++b) {

            const uint8_t* blk = kp + b * 14;

            const float bs =
                __half2float(*(const __half*)blk);

            const uint8_t* qs3 = blk + 2;

            float part[N] = {};

            for (int v = 0; v < 32; ++v) {

                const float code =
                    (float)turbo3_code(qs3,v) - 3.5f;

                #pragma unroll
                for (int g = 0; g < N; ++g) {
                    part[g] +=
                        qs[g][b * 32 + v]
                        * code * 0.25f;
                }
            }

            #pragma unroll
            for (int g = 0; g < N; ++g)
                a[g] += part[g] * bs;
        }

        #pragma unroll
        for (int g = 0; g < N; ++g)
            scores[g] =
                g / G < valid_r &&
                p < first_limit + g / G
                ? a[g] * scale
                : -INFINITY;
    }

    // Preserve the original reduction order
    // independently for each query head.

    #pragma unroll
    for (int g = 0; g < N; ++g) {

        const int r = g / G;
        const int limit = first_limit + r;

        const bool active =
            r < valid_r && p0 < limit;

        const float m =
            block_max(scores[g], sh);

        const float e =
            active && p < limit
            ? expf(scores[g] - m)
            : 0.f;

        sc[g][j] = e;

        const float l = block_sum(e, sh);

        const size_t row =
            (size_t)(tr + g / G) * H
            + h0 + g % G;

        const size_t o = row * n_chunk + c;

        if (j == 0 && active) {
            pm[o] = m;
            pl[o] = l;
        }
    }

    __syncthreads();
    const int n = min(kChunkCells, npos - p0);

    const uint8_t* vp =
        vc + (size_t)kvh * kChunkCells * RB;

    const int vb = j >> 5;
    const int vbit = 3 * (j & 31);

    const int byte =
        vb * 14 + 2 + (vbit >> 3);

    const int shift = vbit & 7;

    float acc[N] = {};

    // V: one packed read/decode,
    // G independent weighted accumulators.
    if (full_tile) {
    for (int k = 0; k < kChunkCells; ++k) {

        const uint8_t* blk =
            vp + (size_t)k * RB;

        int code = blk[byte] >> shift;

        if (shift > 5)
            code |= blk[byte + 1] << (8 - shift);

        code &= 7;

        const float vs =
            __half2float(
                *(const __half*)(blk + vb * 14));

        const float vcode = (float)code - 3.5f;

        #pragma unroll
        for (int g = 0; g < N; ++g)
            acc[g] +=
                sc[g][k] * vs * vcode * 0.25f;
    }

    } else {
    for (int k = 0; k < n; ++k) {

        const uint8_t* blk =
            vp + (size_t)k * RB;

        int code = blk[byte] >> shift;

        if (shift > 5)
            code |= blk[byte + 1] << (8 - shift);

        code &= 7;

        const float vs =
            __half2float(
                *(const __half*)(blk + vb * 14));

        const float vcode = (float)code - 3.5f;

        #pragma unroll
        for (int g = 0; g < N; ++g) {
            if (g / G < valid_r &&
                p0 + k < first_limit + g / G) {
                acc[g] +=
                    sc[g][k] * vs * vcode * 0.25f;
            }
        }
    }

    }

    // Keep the historical inverse Hadamard
    // and original partial-output layout.
    #pragma unroll
    for (int g = 0; g < N; ++g) {

        ob[j] = acc[g];
        fwht256_row(ob);

        const size_t row =
            (size_t)(tr + g / G) * H
            + h0 + g % G;

        const size_t o = row * n_chunk + c;

        if (g / G < valid_r &&
            p0 < first_limit + g / G) {
            q36_store_partial(pacc + o * HD + j, ob[j], pl[o]);
        }

        // All threads must finish reading ob
        // before another head overwrites it.
        __syncthreads();
    }
}

template<int G, typename AccT = float>
__global__ void k_attn_part_turbo3_gqa_window_paged(
    const float* q,
    const uint8_t* const* kpages,
    const uint8_t* const* vpages,
    const int32_t* pos0,
    int t0, int H, int HKV, int ctx,
    float scale, int n_chunk, int chunk0,
    AccT* pacc, float* pm, float* pl,
    RowSel rs) {

    constexpr int HD = 256;
    constexpr int RB = (HD / 32) * 14;

    __shared__ float qs[G][HD];
    __shared__ float sc[G][kChunkCells];
    __shared__ float sh[kThreads];
    __shared__ float ob[HD];

    const int c = blockIdx.x + chunk0;
    const int group = blockIdx.y;
    const int groups_per_token = H / G;

    const int t = t0 + group / groups_per_token;
    const int h0 = (group % groups_per_token) * G;
    const int kvh = h0 / (H / HKV);

    const int npos =
        (rs.cell ? rs.cell[t] : *pos0 + t) + 1;


    const int p0 = c * kChunkCells;
    if (p0 >= npos) return;

    const uint8_t* kc = kpages[c];
    const uint8_t* vc = vpages[c];


    const int j = threadIdx.x;

    #pragma unroll
    for (int g = 0; g < G; ++g) {
        qs[g][j] =
            q[((size_t)t * H + h0 + g) * HD + j];
    }

    __syncthreads();

    const int p = p0 + j;

    float scores[G];

    #pragma unroll
    for (int g = 0; g < G; ++g)
        scores[g] = -INFINITY;

    // K: decode each quantized value once,
    // reuse it for G independent dot products.
    if (p < npos) {

        const uint8_t* kp =
            kc + ((size_t)kvh * kChunkCells + j) * RB;

        float a[G] = {};

        for (int b = 0; b < HD / 32; ++b) {

            const uint8_t* blk = kp + b * 14;

            const float bs =
                __half2float(*(const __half*)blk);

            const uint8_t* qs3 = blk + 2;

            float part[G] = {};

            for (int v = 0; v < 32; ++v) {

                const float code =
                    (float)turbo3_code(qs3,v) - 3.5f;

                #pragma unroll
                for (int g = 0; g < G; ++g) {
                    part[g] +=
                        qs[g][b * 32 + v]
                        * code * 0.25f;
                }
            }

            #pragma unroll
            for (int g = 0; g < G; ++g)
                a[g] += part[g] * bs;
        }

        #pragma unroll
        for (int g = 0; g < G; ++g)
            scores[g] = a[g] * scale;
    }

    // Preserve the original reduction order
    // independently for each query head.

    #pragma unroll
    for (int g = 0; g < G; ++g) {

        const float m = block_max(scores[g], sh);

        const float e =
            p < npos ? expf(scores[g] - m) : 0.f;

        sc[g][j] = e;

        const float l = block_sum(e, sh);

        const size_t row =
            (size_t)(t - t0) * H + h0 + g;

        const size_t o = row * n_chunk + blockIdx.x;

        if (j == 0) {
            pm[o] = m;
            pl[o] = l;
        }
    }

    __syncthreads();
    const int n = min(kChunkCells, npos - p0);

    const uint8_t* vp =
        vc + (size_t)kvh * kChunkCells * RB;

    const int vb = j >> 5;
    const int vbit = 3 * (j & 31);

    const int byte =
        vb * 14 + 2 + (vbit >> 3);

    const int shift = vbit & 7;

    float acc[G] = {};

    // V: one packed read/decode,
    // G independent weighted accumulators.
    for (int k = 0; k < n; ++k) {

        const uint8_t* blk =
            vp + (size_t)k * RB;

        int code = blk[byte] >> shift;

        if (shift > 5)
            code |= blk[byte + 1] << (8 - shift);

        code &= 7;

        const float vs =
            __half2float(
                *(const __half*)(blk + vb * 14));

        const float vcode = (float)code - 3.5f;

        #pragma unroll
        for (int g = 0; g < G; ++g)
            acc[g] += sc[g][k] * vs * vcode * 0.25f;
    }

    // Keep the historical inverse Hadamard
    // and original partial-output layout.
    #pragma unroll
    for (int g = 0; g < G; ++g) {

        ob[j] = acc[g];
        fwht256_row(ob);

        const size_t row =
            (size_t)(t - t0) * H + h0 + g;

        const size_t o = row * n_chunk + blockIdx.x;

        q36_store_partial(pacc + o * HD + j, ob[j], pl[o]);

        // All threads must finish reading ob
        // before another head overwrites it.
        __syncthreads();
    }
}

template<int G, int R, typename AccT = float>
__global__ void k_attn_part_turbo3_tiled_window_paged(
    const float* q,
    const uint8_t* const* kpages,
    const uint8_t* const* vpages,
    const int32_t* pos0,
    int t0, int H, int HKV, int ctx, int nt,
    float scale, int n_chunk, int chunk0,
    AccT* pacc, float* pm, float* pl,
    RowSel rs) {

    constexpr int HD = 256;
    constexpr int N = G * R;
    constexpr int RB = (HD / 32) * 14;

    __shared__ float qs[N][HD];
    __shared__ float sc[N][kChunkCells];
    __shared__ float sh[kThreads];
    __shared__ float ob[HD];

    const int c = blockIdx.x + chunk0;
    const int group = blockIdx.y;
    const int groups_per_token = H / G;


    const int tile = group / groups_per_token;
    const int tr = tile * R;
    const int t = t0 + tr;

    const int h0 =
        (group % groups_per_token) * G;

    const int kvh = h0 / (H / HKV);

    const int valid_r = min(R, nt - tr);

    if (valid_r <= 0) return;

    // Single contiguous sequence only.
    const int first_limit = *pos0 + t + 1;
    const int npos = first_limit + valid_r - 1;

    const int p0 = c * kChunkCells;
    if (p0 >= npos) return;

    const uint8_t* kc = kpages[c];
    const uint8_t* vc = vpages[c];


    const bool full_tile =
        valid_r == R &&
        p0 + kChunkCells <= first_limit;

    const int j = threadIdx.x;

    #pragma unroll
    for (int g = 0; g < N; ++g) {
        const int r = g / G;
        const int h = h0 + g % G;

        qs[g][j] = r < valid_r
            ? q[((size_t)(t+r)*H+h)*HD+j]
            : 0.f;
    }

    __syncthreads();

    const int p = p0 + j;

    float scores[N];

    #pragma unroll
    for (int g = 0; g < N; ++g)
        scores[g] = -INFINITY;

    // K: decode each quantized value once,
    // reuse it for G independent dot products.
    if (p < npos) {

        const uint8_t* kp =
            kc + ((size_t)kvh * kChunkCells + j) * RB;

        float a[N] = {};

        for (int b = 0; b < HD / 32; ++b) {

            const uint8_t* blk = kp + b * 14;

            const float bs =
                __half2float(*(const __half*)blk);

            const uint8_t* qs3 = blk + 2;

            float part[N] = {};

            for (int v = 0; v < 32; ++v) {

                const float code =
                    (float)turbo3_code(qs3,v) - 3.5f;

                #pragma unroll
                for (int g = 0; g < N; ++g) {
                    part[g] +=
                        qs[g][b * 32 + v]
                        * code * 0.25f;
                }
            }

            #pragma unroll
            for (int g = 0; g < N; ++g)
                a[g] += part[g] * bs;
        }

        #pragma unroll
        for (int g = 0; g < N; ++g)
            scores[g] =
                g / G < valid_r &&
                p < first_limit + g / G
                ? a[g] * scale
                : -INFINITY;
    }

    // Preserve the original reduction order
    // independently for each query head.

    #pragma unroll
    for (int g = 0; g < N; ++g) {

        const int r = g / G;
        const int limit = first_limit + r;

        const bool active =
            r < valid_r && p0 < limit;

        const float m =
            block_max(scores[g], sh);

        const float e =
            active && p < limit
            ? expf(scores[g] - m)
            : 0.f;

        sc[g][j] = e;

        const float l = block_sum(e, sh);

        const size_t row =
            (size_t)(tr + g / G) * H
            + h0 + g % G;

        const size_t o = row * n_chunk + blockIdx.x;

        if (j == 0 && active) {
            pm[o] = m;
            pl[o] = l;
        }
    }

    __syncthreads();
    const int n = min(kChunkCells, npos - p0);

    const uint8_t* vp =
        vc + (size_t)kvh * kChunkCells * RB;

    const int vb = j >> 5;
    const int vbit = 3 * (j & 31);

    const int byte =
        vb * 14 + 2 + (vbit >> 3);

    const int shift = vbit & 7;

    float acc[N] = {};

    // V: one packed read/decode,
    // G independent weighted accumulators.
    if (full_tile) {
    for (int k = 0; k < kChunkCells; ++k) {

        const uint8_t* blk =
            vp + (size_t)k * RB;

        int code = blk[byte] >> shift;

        if (shift > 5)
            code |= blk[byte + 1] << (8 - shift);

        code &= 7;

        const float vs =
            __half2float(
                *(const __half*)(blk + vb * 14));

        const float vcode = (float)code - 3.5f;

        #pragma unroll
        for (int g = 0; g < N; ++g)
            acc[g] +=
                sc[g][k] * vs * vcode * 0.25f;
    }

    } else {
    for (int k = 0; k < n; ++k) {

        const uint8_t* blk =
            vp + (size_t)k * RB;

        int code = blk[byte] >> shift;

        if (shift > 5)
            code |= blk[byte + 1] << (8 - shift);

        code &= 7;

        const float vs =
            __half2float(
                *(const __half*)(blk + vb * 14));

        const float vcode = (float)code - 3.5f;

        #pragma unroll
        for (int g = 0; g < N; ++g) {
            if (g / G < valid_r &&
                p0 + k < first_limit + g / G) {
                acc[g] +=
                    sc[g][k] * vs * vcode * 0.25f;
            }
        }
    }

    }

    // Keep the historical inverse Hadamard
    // and original partial-output layout.
    #pragma unroll
    for (int g = 0; g < N; ++g) {

        ob[j] = acc[g];
        fwht256_row(ob);

        const size_t row =
            (size_t)(tr + g / G) * H
            + h0 + g % G;

        const size_t o = row * n_chunk + blockIdx.x;

        if (g / G < valid_r &&
            p0 < first_limit + g / G) {
            q36_store_partial(pacc + o * HD + j, ob[j], pl[o]);
        }

        // All threads must finish reading ob
        // before another head overwrites it.
        __syncthreads();
    }
}