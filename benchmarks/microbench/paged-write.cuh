__global__ void k_attn_prep_turbo3_paged(const float* qg, const float* kx, const float* vx, const float* qw, const float* kw,
                                   float* q, float* gate, uint8_t* const* kpages, uint8_t* const* vpages, int H, int HKV,
                                   int HD, int n_rot, const int32_t* pos0, int ctx, float base, float eps,
                                   const int32_t* rdelta, const int32_t* mtab, RowSel rs) {
    __shared__ float sh[kThreads];
    __shared__ float buf[256], kb[256], vb[256];
    const int head = blockIdx.x, t = blockIdx.y;
    const int pos = rs.cell ? rs.cell[t] : *pos0 + t;
    const int dl = rs.delta ? rs.delta[t] : (rdelta ? *rdelta : 0);
    const bool isq = head < H;
    const float* src = isq ? qg + ((size_t) t * H + head) * 2 * HD : kx + ((size_t) t * HKV + head - H) * HD;
    const int i = threadIdx.x;
    const float v0 = i < HD ? src[i] : 0.f;
    const float s = block_sum(v0 * v0, sh);
    const float r = rsqrtf(s / (float) HD + eps);
    if (i < HD) buf[i] = v0 * r * (isq ? qw[i] : kw[i]);
    __syncthreads();
    if (i >= HD) return;
    float v = buf[i];
    const int half = n_rot / 2;
    if (i < n_rot) {
        const int p = i < half ? i : i - half;
        const int rp = mtab ? __ldg(mtab + (size_t) pos * 3 + p % 3) : pos + dl;
        const float theta = (float) rp * powf(base, -2.0f * (float) p / (float) n_rot);
        float sn, cs;
        sincosf(theta, &sn, &cs);
        v = i < half ? buf[i] * cs - buf[i + half] * sn : buf[i - half] * sn + buf[i] * cs;
    }
    if (isq) {
        q[((size_t) t * H + head) * HD + i] = v;
        gate[((size_t) t * H + head) * HD + i] = qg[((size_t) t * H + head) * 2 * HD + HD + i];
    } else {
        const int kh = head - H, lane = i & 31;
        kb[i] = v;
        vb[i] = vx[((size_t) t * HKV + kh) * HD + i];
        // rotated like fp4: the query the same way (<Hq,Hk> = <q,k>), the output rotated back on the way out
        fwht256_row(kb);
        fwht256_row(vb);
        const int page = pos / kChunkCells;
        const int cell = pos % kChunkCells;

        uint8_t* kc = kpages[page];
        uint8_t* vc = vpages[page];

        const size_t row =
            ((size_t)kh * kChunkCells + cell)
            * (size_t)(HD / 32);   // one block per 32 values
        uint8_t* pk = kc + row * 14;
        uint8_t* pv = vc + row * 14;
        const int b = i >> 5;
        // K first, its stream dropped before V's is built: only one 128-bit accumulator live at a time (STACK 0)
        {
            float amax = fabsf(kb[i]);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            if (lane == 0) *(__half*) (pk + b * 14) = __float2half_rn(amax / 0.875f);
            const Turbo3Bits acc = turbo3_acc_q36(kb[i], lane, amax);
            const unsigned long long lo = acc.lo, hi = acc.hi;
            if (lane < 12) pk[b * 14 + 2 + lane] = turbo3_byte(lo, hi, lane);
        }
        {
            float amax = fabsf(vb[i]);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            if (lane == 0) *(__half*) (pv + b * 14) = __float2half_rn(amax / 0.875f);
            const Turbo3Bits acc = turbo3_acc_q36(vb[i], lane, amax);
            const unsigned long long lo = acc.lo, hi = acc.hi;
            if (lane < 12) pv[b * 14 + 2 + lane] = turbo3_byte(lo, hi, lane);
        }
    }
}