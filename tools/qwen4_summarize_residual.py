"""Validate the five fixed-input SM75 passes before reporting paired timings."""
import filecmp
import math
import re
import statistics
import sys
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def moe_profile(field, log, timed):
    field(f"MOE_EVENTS={int(timed)}$")
    field("MOE_ORDERED_IDS=40960$")
    cache = field(r"CUDA_EXPERT_TOTAL budget_mib=(\d+) layers=5120 hits=(\d+) misses=(\d+) "
                  r"evictions=(\d+) hit_bytes=(\d+) upload_bytes=(\d+) ")
    hits, misses = map(int, cache[1:3])
    require(hits + misses == 40960, "expert count mismatch")
    if not timed:
        require("MOE_STREAM " not in log and "MOE_HOST_MS " not in log, "unexpected timing")
        return cache, {}
    expected = dict(pack=5120, upload=misses, hit=hits, miss=misses, shared=5120, merge=5120)
    values = {}
    for key, count in expected.items():
        total = float(field(rf"MOE_STREAM phase={key} calls={count} ms=(\S+)$"))
        values[key] = total / 128
    host = field(r"MOE_HOST_MS upload_api=(\S+) route_read=(\S+) result_read=(\S+) collect=(\S+)$")
    for key, value in zip(("upload_api", "route_read", "result_read", "collect"), host):
        values[key] = float(value) / 128
    require(all(math.isfinite(x) and x >= 0 for x in values.values()), "invalid MoE timing")
    return cache, values


def shadow_profile(field, log, active, misses):
    field(f"SHADOW_MASKS=5120 enabled={int(active)}$")
    if not active:
        require("SHADOW_ROWS " not in log and "SHADOW_MS_POS " not in log, "unexpected CPU shadow work")
        return {}
    row = field(r"SHADOW_ROWS workers=([1-8]) batches=(\d+) late=(\d+) misses=(\d+) exact=(\d+) "
                r"values=(\d+) max_abs=(\S+) rmse=(\S+) worst_pos=(\d+) layer=(\d+) expert=(\d+) lane=(\d+)$")
    workers, batches, late, observed, exact, count = map(int, row[:6])
    require(observed == misses and count == misses * 2048 and exact <= misses, "shadow row count")
    require(0 < batches <= 5120 and batches <= misses <= 8*batches and late <= batches, "shadow batches")
    require(all(int(v) < limit for v, limit in zip(row[8:], (128, 40, 256, 2048))), "invalid shadow location")
    times = field(r"SHADOW_MS_POS cpu=(\S+) dispatch=(\S+) tail=(\S+) join=(\S+) read=(\S+) upload=(\S+)$")
    metrics = list(map(float, (*row[6:8], *times)))
    require(all(math.isfinite(x) and x >= 0 for x in metrics), "invalid CPU comparison")
    require(metrics[1] <= metrics[0] and metrics[2] > 0 and metrics[4] <= metrics[2], "inconsistent CPU metrics")
    print(f"CPU_SHADOW workers={workers} rows_exact={exact}/{misses} late_batches={late}/{batches} "
          f"max_abs={row[6]} rmse={row[7]} worst_pos={row[8]} layer={row[9]} expert={row[10]} lane={row[11]}")
    return dict(zip(("cpu", "dispatch", "tail", "join", "read", "upload"), metrics[2:]))


def pin_profile(field, active):
    count, size = field(r"PINNED_EXPERTS tensors=(\d+) bytes=(\d+)$")
    require((int(count), int(size)) == ((120, 10452 << 20) if active else (0, 0)),
            "wrong registration state")
    ms = float(field(r"PROFILE stage=moe seconds=\S+ ms_per_token=(\S+) "))
    require(math.isfinite(ms) and ms > 0, "invalid MoE time")
    return ms


def overlap_profile(field, log, active, misses):
    field(f"OVERLAP_ENABLED={int(active)}$")
    if not active:
        require("OVERLAP_STATS " not in log, "unexpected asynchronous transfers")
        return None
    stats = tuple(map(int, field(r"OVERLAP_STATS independent=(\d+) fallback=(\d+) "
                                 r"async_experts=(\d+) serial_experts=(\d+)$")))
    independent, fallback, queued, serial = stats
    require(independent + fallback == 5120, "invalid overlap batch count")
    require(queued + serial == misses and 0 < queued <= 8 * independent and
            fallback <= serial <= 8 * fallback, "invalid overlap transfer count")
    return stats


def grouped_profile(field, log, active, transfers):
    field(f"GROUPED_ENABLED={int(active)}$")
    if not active:
        require("GROUPED_STATS " not in log, "unexpected grouped computation")
        return None
    stats = tuple(map(int, field(r"GROUPED_STATS waves=(\d+) experts=(\d+) routed_launches=(\d+)$")))
    waves, experts, launches = stats
    independent, fallback, queued, _ = transfers
    require(experts == independent * 8 and independent > 0, "wrong grouped expert count")
    # At most one resident wave plus four pairs. An all-miss layer needs four waves.
    require(max(independent, (queued+1)//2) <= waves <= min(independent*5, independent+queued),
            "wrong wave count")
    require(launches == 3*waves + 40*fallback, "wrong routed launch count")
    return stats


def planes_profile(field, active):
    enabled, elapsed = field(r"HEAD_PLANES enabled=([01]) setup_ms=(\S+)$")
    setup = float(elapsed)
    require(int(enabled) == active and math.isfinite(setup) and
            (setup > 0 if active else setup == 0), "invalid head setup")
    ms = float(field(r"PROFILE stage=logits seconds=\S+ ms_per_token=(\S+) "))
    require(math.isfinite(ms) and ms > 0, "invalid logits time")
    return ms, setup


def hcplanes_profile(field, active, shared=False):
    prefix, expected = ("SHARED_PLANES", 120) if shared else ("HC_PLANES", 160)
    count, elapsed = field(prefix + r" matrices=(\d+) setup_ms=(\S+)$")
    setup = float(elapsed)
    require(int(count) == (expected if active else 0) and math.isfinite(setup) and
            (setup > 0 if active else setup == 0), f"invalid {prefix} setup")
    return setup


def kpack_profile(field, log, active):
    mats = re.findall(r"^CUDA_GDN_MATRIX blk\.(\d+)\.(attn_qkv_gate|ssm_out)\.weight type=(\d+)$", log, re.M)
    keys = {(str(l), name) for l in range(40) if l%4 != 3 for name in ("attn_qkv_gate","ssm_out")}
    require(len(mats) == 60 and {(l,n) for l,n,_ in mats} == keys, "invalid GDN inventory")
    counts = tuple(sum(int(t)==kind for _,_,t in mats) for kind in (12,13,14))
    require(sum(counts)>0, "no compatible GDN matrices")
    calls = tuple(map(int, field(r"GDN_KPACK enabled=([01]) q4=(\d+) q5=(\d+) q6=(\d+)$")))
    require(calls == (int(active), *(128*n*int(active) for n in counts)), "wrong GDN packed calls")
    return sorted(mats), counts


def qsapack_profile(field, log, active):
    mats = re.findall(r"^CUDA_QSA_MATRIX blk\.(\d+)\.attn_(q|k|v|output)\.weight type=(\d+)$", log, re.M)
    layers = range(3,40,4)
    roles = ("q","k","v","output")
    types = {(int(l),role):int(t) for l,role,t in mats}
    require(len(mats)==40 and set(types)=={(l,r) for l in layers for r in roles}, "invalid QSA inventory")
    require(set(types.values()) <= {0,8,12,13,14}, "unsupported QSA type")
    counts = tuple(list(types.values()).count(t) for t in (12,13,14))
    reused = 0
    for layer in layers:
        # F32 consumes the original vector. K formats all consume Q8_K.
        formats = [types[layer,r] for r in roles[:3]]
        packed = [8 if t==8 else 15 for t in formats if t]
        reused += sum(x==y for x,y in zip(packed,packed[1:]))
    require(sum(counts)+reused>0, "no compatible QSA projections")
    actual = tuple(map(int, field(r"QSA_KPACK enabled=([01]) q4=(\d+) q5=(\d+) q6=(\d+) reused=(\d+)$")))
    expected = (int(active), *(128*n*int(active) for n in (*counts,reused)))
    require(actual==expected, "wrong QSA packed calls or reuse count")
    return types, counts, reused


def iqpack_profile(field, active):
    enabled, experts = map(int,field(r"IQPACK enabled=([01]) experts=(\d+)$"))
    require(enabled==int(active) and experts==(40960 if active else 0), "wrong IQPACK expert count")


def direct_profile(field, active):
    counts = tuple(map(int, field(r"HC_DIRECT enabled=([01]) gdn=(\d+) qsa=(\d+) moe=(\d+)$")))
    require(counts == ((1,3840,1280,5120) if active else (0,0,0,0)), "invalid HC handoff counts")
    # Work submitted in HC can now finish in its consumer. Only compare
    # combined times across the boundary, never HC in isolation.
    def stage(name):
        ms = float(field(rf"PROFILE stage={name} seconds=\S+ ms_per_token=(\S+) "))
        require(math.isfinite(ms) and ms > 0, "invalid GPU stage time")
        return ms
    return stage("hc_attention")+stage("gdn")+stage("qsa"), stage("hc_ffn")+stage("moe")


def check_batch(run, counters, transfers, groups, shared_moves=None, direct=False, decay=False, planes=False):
    from qwen4_cache_replay import MIB, batch_replay, expected_counts, load, replay
    sizes, rows, _ = load(run / "native.f32.routes", 128, None)
    budget = counters[0][0]*MIB
    candidate = batch_replay(rows, sizes, budget, 32, decay=planes)
    shared = shared_moves is not None
    control = candidate if shared else replay(rows, sizes, "global_lru", budget, 32)
    if shared:
        if decay:
            candidate = batch_replay(rows, sizes, budget, 32, decay=True)
        moved = candidate["miss_groups"]
        expected_moves = [moved]*5 if direct else [0,0,moved,moved,0]
        if decay:
            base = control["miss_groups"]
            expected_moves = [base,base,moved,moved,base]
        require(moved > 0 and shared_moves == expected_moves, "wrong shared scheduling count")
    for i, counts in enumerate(counters):
        active = i in (2,3)
        expected = candidate if active else control
        require(counts == expected_counts(expected), f"pass {i}: cache replay mismatch")
        if active or shared:
            require(transfers[i][1] == 0 and groups[i][0] == expected["waves"],
                    "batch fallback or wrong wave count")
        ref = 2 if active and (decay or not shared) else 0
        require(transfers[i] == transfers[ref] and groups[i] == groups[ref],
                "different schedules within a cache policy")
    return control, candidate


def summarize(run, moe=False, shadow=False, pin=False, overlap=False, grouped=False, batch=False, shared=False, direct=False, decay=False, planes=False, hcplanes=False, sharedplanes=False, kpack=False, qsapack=False, iqpack=False):
    qsapack = qsapack or iqpack
    kpack = kpack or qsapack
    qsa_inventory = None
    qsa_ms = [[], []]
    sharedplanes = sharedplanes or kpack
    inventory = None
    gdn_ms = [[], []]
    hcplanes = hcplanes or sharedplanes
    shared_setup = []
    planes = planes or hcplanes
    hc_setup = []
    direct = direct or decay or planes
    heads = [[], []]
    shared = shared or direct
    combined = [[], []]
    shared_moves = [] if shared else None
    batch = batch or shared
    grouped = grouped or batch
    counters = []
    overlap = overlap or grouped
    group_stats = []
    pin = pin or overlap
    overlap_stats = []
    moe = moe or shadow or pin
    moe_times = [[], []]
    ids = (run / "tokens.ids").read_text().split()
    passes = (run / "forward.log").read_text().split("FORWARD_RUN_BEGIN ")[1:]
    require(len(ids) == 128 and len(passes) == 5, "expected 128 IDs and five passes")
    modes = ["VERIFY", "GRAPH", "NATIVE", "NATIVE", "GRAPH"]
    files = ["native.f32.verify", "graph.f32", "native.f32", "native.f32.b2", "native.f32.a2"]
    if moe:
        modes = ["VERIFY"] + ["NATIVE"] * 4
        files[1] = "control.f32"
    reference = None
    samples = []
    steps = [[], []]
    for i, (log, mode, name) in enumerate(zip(passes, modes, files)):
        def field(pattern):
            matches = re.findall("^" + pattern, log, re.M)
            require(len(matches) == 1, f"pass {i}: expected one {pattern}")
            return matches[0]

        require(Path(field(r"output=(.+) force_cpu=0$")).name == name, "wrong pass order")
        for marker in (f"RESIDUAL_MODE={mode}", "HEAD_DEVICE=CUDA", "TRUNK_HC_DEVICE=CUDA",
                       "QSA_DEVICE=CUDA_SHORT_DENSE", "MOE_DEVICE=CUDA_RESIDENT",
                       "CUDA_ROUTER_MODE=WARP_PARALLEL", "CUDA_ROUTER_SELF_TEST bit_exact=6/6"):
            field(marker + "$")
        field("CUDA_GDN_LAYERS=30/30 ")
        field("CUDA_MOE_TOTAL calls=5120 ")
        field("PROFILE_TOTAL tokens=128 ")
        field("FORWARD_RUN_END output=")
        tokens = re.findall(r"^TOKEN pos=(\d+) id=(\d+) ", log, re.M)
        require(tokens == list(zip(map(str, range(128)), ids)), "fixed input sequence changed")
        times = field(r"RESIDUAL_TIMING step_s=(\S+) write_s=(\S+) argmax_s=(\S+) verified=(\d+)$")
        require(int(times[3]) == (10240 if i == 0 else 0), "invalid residual count")
        step, write, argmax = map(float, times[:3])
        combine = sum(float(field(rf"PROFILE stage=combine_{side} seconds=\S+ ms_per_token=(\S+) "))
                      for side in ("attn", "ffn"))
        require(all(math.isfinite(x) and x > 0 for x in (step, write, argmax, combine)), "bad timing")
        path = run / name
        require(path.stat().st_size == 128 * 248320 * 4, f"bad logits size: {name}")
        require(filecmp.cmp(run / files[1], path, shallow=False), f"logits differ: {name}")
        timed = i in (2, 3)
        label = mode
        if moe:
            cache, values = moe_profile(field, log, timed and not shadow and not pin)
            if shadow:
                values = shadow_profile(field, log, timed, int(cache[2]))
            if reference is None:
                reference = cache
            if batch:
                field(f"BATCH_CACHE_ENABLED={int(shared or timed)}$")
                if shared:
                    field(f"EARLY_SHARED_ENABLED={int(direct or timed)}$")
                    if direct:
                        if planes:
                            field("CACHE_DECAY4=1$")
                            head = planes_profile(field, hcplanes or timed)
                            if hcplanes:
                                elapsed = hcplanes_profile(field, sharedplanes or timed)
                                if sharedplanes:
                                    extra = hcplanes_profile(field, kpack or timed, shared=True)
                                    if kpack:
                                        mats, counts = kpack_profile(field, log, qsapack or timed)
                                        if qsapack:
                                            types, qcounts, reuse = qsapack_profile(field, log, iqpack or timed)
                                            if iqpack:
                                                iqpack_profile(field, timed)
                                            if qsa_inventory is None:
                                                qsa_inventory = types
                                            require(types == qsa_inventory, "changed QSA inventory")
                                            if i:
                                                qsa_ms[int(timed)].append(float(field(r"PROFILE stage=qsa seconds=\S+ ms_per_token=(\S+) ")))
                                        if inventory is None:
                                            inventory = mats
                                        require(mats == inventory, "changed GDN inventory")
                                        elapsed += extra
                                        if i:
                                            gdn_ms[int(timed)].append(float(field(r"PROFILE stage=gdn seconds=\S+ ms_per_token=(\S+) ")))
                                    elif timed:
                                        shared_setup.append(extra)
                                    head = (head[0],head[1]+elapsed)
                                elif timed:
                                    hc_setup.append(elapsed)
                            if i:
                                heads[int(timed)].append(head)
                        elif decay:
                            field(f"CACHE_DECAY4={int(timed)}$")
                        values_pair = direct_profile(field, planes or decay or timed)
                        if i:
                            combined[int(timed)].append(values_pair)
                    shared_moves.append(int(field(r"SHARED_SCHEDULE calls=5120 before_wait=(\d+)$")))
                used, peak = field(r"CUDA_EXPERT_TOTAL .* used_bytes=(\d+) peak_bytes=(\d+) ")
                counters.append(tuple(map(int, (cache[0], 5120, *cache[1:], used, peak))))
            else:
                require(cache == reference, "cache activity differs between passes")
            if timed:
                samples.append(values)
            label = ("SHADOW" if shadow else "EVENTS") if timed else "CONTROL"
        if pin:
            ms = pin_profile(field, overlap or timed)
            if overlap:
                stats = overlap_profile(field, log, grouped or timed, int(cache[2]))
                if grouped or timed:
                    overlap_stats.append(stats)
                if grouped:
                    group = grouped_profile(field, log, batch or timed, stats)
                    if batch or timed:
                        group_stats.append(group)
                    if iqpack:
                        label = "IQPACK" if timed else "QSAPACK"
                    elif qsapack:
                        label = "QSAPACK" if timed else "KPACK"
                    elif kpack:
                        label = "KPACK" if timed else "SHAREDPLANES"
                    elif sharedplanes:
                        label = "SHAREDPLANES" if timed else "HCPLANES"
                    elif hcplanes:
                        label = "HCPLANES" if timed else "PLANES"
                    elif planes:
                        label = "PLANES" if timed else "DECAY4"
                    elif decay:
                        label = "DECAY4" if timed else "DIRECT"
                    elif direct:
                        label = "DIRECT" if timed else "SHARED"
                    elif shared:
                        label = "EARLY_SHARED" if timed else "BATCH"
                    elif batch:
                        label = "BATCH" if timed else "GLOBAL_LRU"
                    else:
                        label = "GROUPED" if timed else "OVERLAP"
                else:
                    label = "OVERLAP" if timed else "SERIAL"
            else:
                label = "PINNED" if timed else "PAGEABLE"
            if i:
                moe_times[int(timed)].append(ms)
                if direct:
                    print(f"{label} hc_attn_block_ms_pos={values_pair[0]:.5f} hc_moe_ms_pos={values_pair[1]:.5f}")
                else:
                    print(f"{label} moe_ms_pos={ms:.5f}")
        if i:
            steps[int(timed)].append(step)
            print(f"{label} step_pos_s={128/step:.4f} combine_ms_pos={combine:.4f} "
                  f"write_ms_pos={write*1000/128:.4f} argmax_ms_pos={argmax*1000/128:.4f}")
    if batch:
        policies = check_batch(run, counters, overlap_stats, group_stats, shared_moves, direct, decay, planes)
    if overlap and not batch:
        require(len(overlap_stats) == (5 if grouped else 2) and len(set(overlap_stats)) == 1,
                "different transfer schedules")
    if grouped and not batch:
        require(len(group_stats) == 2 and group_stats[0] == group_stats[1], "different grouped schedules")
    a, b = map(statistics.mean, steps)
    print("RESIDUAL_BIT_EXACT=PASS checks=10240 FULL_LOGITS_BIT_EXACT=PASS passes=5")
    if batch:
        ma, mb = map(statistics.mean, moe_times)
        print("ORDERED_ROUTES=PASS CACHE_REPLAY=PASS passes=5")
        if hcplanes:
            (aa, af), (ba, bf) = [tuple(map(statistics.mean,zip(*samples))) for samples in combined]
            (ha, sa), (hb, sb) = [tuple(map(statistics.mean,zip(*samples))) for samples in heads]
            cache = policies[0]["full"]
            if kpack:
                ga, gb = map(statistics.mean,gdn_ms)
                if qsapack:
                    qa, qb = map(statistics.mean,qsa_ms)
                    if iqpack:
                        print(f"IQPACK_CHECK experts=40960 waves={group_stats[2][0]} hits={cache['hits']} "
                              f"misses={cache['misses']} upload_mib_pos={cache['upload_mib_pos']:.3f}")
                        print(f"IQPACK_ABBA qsapack_pos_s={128/a:.4f} iqpack_pos_s={128/b:.4f} gain_pct={(a/b-1)*100:.2f} "
                              f"hc_moe_a_ms_pos={af:.5f} hc_moe_b_ms_pos={bf:.5f} moe_saved_ms_pos={af-bf:.5f} "
                              f"saved_ms_pos={(a-b)*1000/128:.5f} gain_with_setup_pct={((a+sa/1000)/(b+sb/1000)-1)*100:.2f}")
                        return
                    print(f"QSAPACK_CHECK q4={qcounts[0]} q5={qcounts[1]} q6={qcounts[2]} calls={128*sum(qcounts)} "
                          f"reused={128*reuse} gdn_calls={128*sum(counts)} upload_mib_pos={cache['upload_mib_pos']:.3f}")
                    print(f"QSAPACK_ABBA kpack_pos_s={128/a:.4f} qsapack_pos_s={128/b:.4f} gain_pct={(a/b-1)*100:.2f} "
                          f"qsa_a_ms_pos={qa:.5f} qsa_b_ms_pos={qb:.5f} attn_saved_ms_pos={aa-ba:.5f} "
                          f"saved_ms_pos={(a-b)*1000/128:.5f} gain_with_setup_pct={((a+sa/1000)/(b+sb/1000)-1)*100:.2f}")
                    return
                print(f"KPACK_CHECK q4={counts[0]} q5={counts[1]} q6={counts[2]} calls={128*sum(counts)} "
                      f"decay4_hits={cache['hits']} upload_mib_pos={cache['upload_mib_pos']:.3f}")
                print(f"KPACK_ABBA sharedplanes_pos_s={128/a:.4f} kpack_pos_s={128/b:.4f} gain_pct={(a/b-1)*100:.2f} "
                      f"gdn_a_ms_pos={ga:.5f} gdn_b_ms_pos={gb:.5f} attn_saved_ms_pos={aa-ba:.5f} "
                      f"saved_ms_pos={(a-b)*1000/128:.5f} gain_with_setup_pct={((a+sa/1000)/(b+sb/1000)-1)*100:.2f}")
                return
            setup = statistics.mean(shared_setup if sharedplanes else hc_setup)
            tag, matrices, base, test, stage = (
                ("SHAREDPLANES",120,"hcplanes","sharedplanes","shared") if sharedplanes else
                ("HCPLANES",160,"planes","hcplanes","hc"))
            print(f"{tag}_CHECK matrices={matrices} decay4_hits={cache['hits']} upload_mib_pos={cache['upload_mib_pos']:.3f}")
            print(f"{tag}_ABBA {base}_pos_s={128/a:.4f} {test}_pos_s={128/b:.4f} gain_pct={(a/b-1)*100:.2f} "
                  f"attn_saved_ms_pos={aa-ba:.5f} moe_saved_ms_pos={af-bf:.5f} saved_ms_pos={(a-b)*1000/128:.5f} "
                  f"logits_a_ms_pos={ha:.5f} logits_b_ms_pos={hb:.5f} {stage}_setup_ms={setup:.4f} "
                  f"gain_with_setup_pct={((a+sa/1000)/(b+(sb+setup)/1000)-1)*100:.2f}")
            return
        if planes:
            (ha, _), (hb, setup) = [tuple(map(statistics.mean,zip(*samples))) for samples in heads]
            cache = policies[0]["full"]
            print(f"PLANES_CHECK decay4_hits={cache['hits']} upload_mib_pos={cache['upload_mib_pos']:.3f}")
            print(f"PLANES_ABBA decay_pos_s={128/a:.4f} planes_pos_s={128/b:.4f} gain_pct={(a/b-1)*100:.2f} "
                  f"logits_a_ms_pos={ha:.5f} logits_b_ms_pos={hb:.5f} saved_ms_pos={(a-b)*1000/128:.5f} "
                  f"setup_ms={setup:.4f} gain_with_setup_pct={(a/(b+setup/1000)-1)*100:.2f}")
            return
        if decay:
            for policy in policies:
                full = policy["full"]
                print(f"CACHE policy={policy['policy']} hits={full['hits']} misses={full['misses']} "
                      f"before_wait={policy['miss_groups']} waves={policy['waves']} "
                      f"upload_mib_pos={full['upload_mib_pos']:.3f}")
            saved = policies[0]["full"]["upload_mib_pos"] - policies[1]["full"]["upload_mib_pos"]
            af, bf = [statistics.mean(pair[1] for pair in samples) for samples in combined]
            print(f"DECAY_ABBA direct_pos_s={128/a:.4f} decay_pos_s={128/b:.4f} gain_pct={(a/b-1)*100:.2f} "
                  f"saved_mib_pos={saved:.3f} saved_ms_pos={(a-b)*1000/128:.5f} hc_moe_saved_ms_pos={af-bf:.5f}")
            return
        if shared:
            from qwen4_cache_replay import print_prefetch
            full = policies[0]["full"]
            print(f"SHARED_CHECK calls=5120 before_wait={shared_moves[2]} hits={full['hits']} "
                  f"misses={full['misses']} upload_mib_pos={full['upload_mib_pos']:.3f}")
            if direct:
                (aa, af), (ba, bf) = [tuple(map(statistics.mean,zip(*samples))) for samples in combined]
                print("DIRECT_CHECK links=10240 copies_removed_pos=160 payload_saved_mib_pos=1.250")
                print(f"DIRECT_ABBA shared_pos_s={128/a:.4f} direct_pos_s={128/b:.4f} gain_pct={(a/b-1)*100:.2f} "
                      f"saved_ms_pos={(a-b)*1000/128:.5f} attn_saved_ms_pos={aa-ba:.5f} moe_saved_ms_pos={af-bf:.5f}")
                return
            print(f"SHARED_ABBA batch_pos_s={128/a:.4f} early_pos_s={128/b:.4f} gain_pct={(a/b-1)*100:.2f} "
                  f"batch_moe_ms_pos={ma:.5f} early_moe_ms_pos={mb:.5f} saved_ms_pos={(a-b)*1000/128:.5f}")
            print_prefetch(policies[0])
            return
        for policy, idx in zip(policies, (0, 2)):
            full, tail = policy["full"], policy["evaluation"]
            print(f"CACHE policy={policy['policy']} hits={full['hits']} misses={full['misses']} "
                  f"evictions={full['evictions']} upload_mib_pos={full['upload_mib_pos']:.3f} "
                  f"eval_mib_pos={tail['upload_mib_pos']:.3f} eval_p95_mib={tail['p95_mib_pos']:.3f} "
                  f"waves={group_stats[idx][0]} fallback={overlap_stats[idx][1]}")
        print(f"BATCH_ABBA global_pos_s={128/a:.4f} batch_pos_s={128/b:.4f} gain_pct={(a/b-1)*100:.2f} "
              f"global_moe_ms_pos={ma:.5f} batch_moe_ms_pos={mb:.5f} saved_ms_pos={(a-b)*1000/128:.5f}")
        return
    if moe:
        if overlap:
            ma, mb = map(statistics.mean, moe_times)
            independent, fallback, queued, serial = overlap_stats[0]
            if grouped:
                waves, experts, launches = group_stats[0]
                print(f"GROUPED_ABBA overlap_pos_s={128/a:.4f} grouped_pos_s={128/b:.4f} gain_pct={(a/b-1)*100:.2f} "
                      f"overlap_moe_ms_pos={ma:.5f} grouped_moe_ms_pos={mb:.5f} saved_ms_pos={(a-b)*1000/128:.5f}")
                print(f"GROUPED_KERNELS waves={waves} experts={experts} baseline_launches=204800 "
                      f"routed_launches={launches} reduction_pct={100*(1-launches/204800):.2f}")
            else:
                print(f"OVERLAP_ABBA serial_pos_s={128/a:.4f} overlap_pos_s={128/b:.4f} gain_pct={(a/b-1)*100:.2f} "
                      f"serial_moe_ms_pos={ma:.5f} overlap_moe_ms_pos={mb:.5f} saved_ms_pos={(a-b)*1000/128:.5f}")
            print(f"OVERLAP_BATCHES independent={independent} fallback={fallback} "
                  f"async_experts={queued} serial_experts={serial}")
        elif pin:
            ma, mb = map(statistics.mean, moe_times)
            print(f"PIN_ABBA pageable_pos_s={128/a:.4f} pinned_pos_s={128/b:.4f} gain_pct={(a/b-1)*100:.2f} "
                  f"pageable_moe_ms_pos={ma:.5f} pinned_moe_ms_pos={mb:.5f}")
        elif shadow:
            print(f"SHADOW_ABBA control_pos_s={128/a:.4f} diagnostic_pos_s={128/b:.4f} overhead_pct={(b/a-1)*100:.2f}")
        else:
            print(f"MOE_ABBA control_pos_s={128/a:.4f} events_pos_s={128/b:.4f} time_overhead_pct={(b/a-1)*100:.2f}")
        print(f"ORDERED_ROUTES=PASS hits={reference[1]} misses={reference[2]} "
              f"upload_mib_pos={int(reference[5])/128/2**20:.3f}")
        if pin:
            return
        for key in samples[0]:
            x, y = (sample[key] for sample in samples)
            print(f"{key} ms_pos={(x+y)/2:.5f} B1={x:.5f} B2={y:.5f}")
        if shadow:
            print("CPU outputs are diagnostic only. GPU produced every logit. CPU timings overlap the full GPU finish.")
            return
        print("Stream intervals include possible gaps. Host API waits overlap GPU work. Do not sum them.")
        return
    print(f"FIXED_INPUT graph_pos_s={128/a:.4f} native_pos_s={128/b:.4f} gain_pct={(a/b-1)*100:.2f}")


if __name__ == "__main__":
    mode = sys.argv[2] if len(sys.argv) > 2 else "residual"
    summarize(Path(sys.argv[1]), moe=mode == "moe", shadow=mode == "shadow", pin=mode == "pin",
              overlap=mode == "overlap", grouped=mode == "grouped", batch=mode == "batch", shared=mode == "shared", direct=mode == "direct", decay=mode == "decay", planes=mode == "planes", hcplanes=mode == "hcplanes", sharedplanes=mode == "sharedplanes", kpack=mode == "kpack", qsapack=mode == "qsapack", iqpack=mode == "iqpack")
