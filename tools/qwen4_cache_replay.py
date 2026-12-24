"""Offline Qwen4 cache comparison. Inputs: compact Mini-Strata routes or Q4TRACE1 + GGUF."""
import argparse
import bisect
from collections import Counter, OrderedDict, defaultdict
import heapq
import json
import math
from pathlib import Path
import re
import struct

from qwen4_expert_cache_sim import LAYERS, EXPERTS, TOPK, MIB, read_routes, expert_sizes

POLICIES = ("global_lru", "layer_lru", "crf8", "multi", "admit", "adaptive")
HALVES = (16, 128, 1024)


def load(path, tokens, model):
    with path.open("rb") as f:
        magic = f.read(8)
        if magic == b"Q4TRACE1":
            if not model:
                raise ValueError("Q4TRACE1 needs --model GGUF")
            return expert_sizes(model), read_routes(path, tokens), "reference"
        if magic != b"Q4ROUTE1" or path.stat().st_size != 8 + 4*LAYERS + tokens*LAYERS*TOPK:
            raise ValueError("invalid native route file or token count")
        sizes = dict(enumerate(struct.unpack("<40I", f.read(4*LAYERS))))
        valid = {4096*(a+b+c) for a in (82,110,136) for b in (82,110,136) for c in (82,110,136)}
        if any(n not in valid for n in sizes.values()):
            raise ValueError("invalid IQ expert payload")
        rows = []
        for pos in range(tokens):
            row = []
            for layer in range(LAYERS):
                ids = f.read(TOPK)
                if len(set(ids)) != TOPK:
                    raise ValueError(f"invalid top8 at {pos}/{layer}")
                row.extend((layer, e) for e in ids)
            rows.append(row)
        return sizes, rows, "native"


class Arena:
    """Best fit with lowest-address tie break, mirroring ExpertCacheIndex."""
    def __init__(self, budget):
        self.by_offset = [(0, budget)]
        self.by_size = [(budget, 0)]

    def _remove(self, start, n):
        self.by_offset.remove((start, n))
        self.by_size.remove((n, start))

    def _add(self, start, n):
        bisect.insort(self.by_offset, (start, n))
        bisect.insort(self.by_size, (n, start))

    def take(self, n):
        i = bisect.bisect_left(self.by_size, (n,))
        if i == len(self.by_size):
            return None
        size, start = self.by_size[i]
        self._remove(start, size)
        if size > n:
            self._add(start+n, size-n)
        return start

    def release(self, start, n):
        i = bisect.bisect_left(self.by_offset, (start,))
        if i < len(self.by_offset):
            right, length = self.by_offset[i]
            if start+n == right:
                self._remove(right, length)
                n += length
        if i:
            left, length = self.by_offset[i-1]
            if left+length == start:
                self._remove(left, length)
                start, n = left, n+length
        self._add(start, n)


class Cache:
    def __init__(self, policy, budget, sizes, costs=None):
        self.policy, self.sizes, self.costs = policy, sizes, costs
        self.staging = TOPK*max(sizes.values()) if policy in ("admit", "adaptive") else 0
        self.capacity = budget-self.staging
        if self.capacity < max(sizes.values()):
            raise ValueError("budget too small for expert cache and transit")
        self.arena = Arena(self.capacity)
        self.live = OrderedDict()
        self.history = {}
        self.heap = []
        self.evict = self.bypass = self.used = self.peak = self.serial = 0

    def score(self, key, pos):
        last, total, freq = self.history[key]
        age = pos-last
        if self.policy == "crf8":
            # 8 classes for decayed counts below 1, [1,2), ... and >=64.
            return max(0, min(7, math.floor(math.log2(freq[1])-age/128)+1))
        rates = [f*2**(-age/h)/min(pos+1, h) for h, f in zip(HALVES, freq)]
        utility = (4*rates[0]+2*rates[1]+rates[2]+total/(pos+1))/8
        if self.policy == "adaptive":
            # Proxy when no observed transfer costs are supplied: prioritise
            # layers with more missed bytes per request in previous positions.
            utility *= self.pressure[key[0]]
            if self.costs is not None:
                utility *= self.costs[key[0]]*MIB/self.sizes[key[0]]
        return utility

    def begin(self, pos, pressure):
        self.pressure = pressure
        if self.policy not in ("global_lru", "layer_lru"):
            self.heap = [(self.score(k, pos), stamp, k) for k, (_, stamp) in self.live.items()]
            heapq.heapify(self.heap)

    def access(self, key, pos):
        self.serial += 1
        n = self.sizes[key[0]]
        ranked = self.policy not in ("global_lru", "layer_lru")
        if ranked:
            last, total, freq = self.history.get(key, (pos, 0, (0,0,0)))
            counts = tuple(1+v*2**((last-pos)/h) for v, h in zip(freq, HALVES))
            self.history[key] = (pos, total+1, counts)
            rank = (self.score(key, pos), self.serial, key)
        if key in self.live:
            offset, _ = self.live.pop(key)
            hit = True
        else:
            hit = False
            displaced = False
            offset = self.arena.take(n)
            while offset is None:
                if ranked:
                    while True:
                        low, stamp, victim = self.heap[0]
                        if self.live.get(victim, (None, None))[1] == stamp:
                            break
                        heapq.heappop(self.heap)
                    # Compare before the first eviction only. A bypass must
                    # never destroy resident entries or consume cache space.
                    if self.staging and rank[0] <= low and not displaced:
                        self.bypass += 1
                        return False
                    heapq.heappop(self.heap)
                else:
                    victim = next(iter(self.live))
                addr, _ = self.live.pop(victim)
                size = self.sizes[victim[0]]
                self.arena.release(addr, size)
                self.evict += 1
                displaced = True
                self.used -= size
                offset = self.arena.take(n)
            self.used += n
            self.peak = max(self.peak, self.used)
        self.live[key] = (offset, self.serial)
        if ranked:
            heapq.heappush(self.heap, rank)
        return hit


def replay(rows, sizes, policy, budget, warm, costs=None):
    if policy not in POLICIES or not 0 <= warm < len(rows):
        raise ValueError("bad policy or split")
    if policy == "layer_lru":
        caches = [Cache(policy, budget//LAYERS + (i < budget%LAYERS), {i:sizes[i]}) for i in range(LAYERS)]
    else:
        caches = [Cache(policy, budget, sizes, costs)]
    pressure = [1.0]*LAYERS
    results = []
    for pos, row in enumerate(rows):
        for cache in caches:
            cache.begin(pos, pressure)
        missed = [0]*LAYERS
        hits = 0
        for key in row:
            layer = key[0]
            if caches[layer if len(caches)>1 else 0].access(key, pos):
                hits += 1
            else:
                missed[layer] += sizes[layer]
        # An eight-position EWMA of byte pressure. No look-ahead.
        mean = max(1, sum(missed)/LAYERS)
        pressure = [0.875*old+0.125*(0.5+min(2, n/mean)/2) for old,n in zip(pressure, missed)]
        results.append((hits, missed, sum(c.evict for c in caches), sum(c.bypass for c in caches)))

    return rollup(results, sizes, policy, budget, warm, sum(c.staging for c in caches),
                  sum(c.used for c in caches), caches[0].peak if len(caches)==1 else None)


class PrefetchAudit:
    """One prospective transfer per next layer. Never change cache contents."""
    def __init__(self):
        self.transitions = defaultdict(Counter)
        self.static = defaultdict(Counter)
        self.stats = {k: Counter(useful=0, wasted=0, resident_selected=0, resident_other=0,
                                 skipped=0, useful_bytes=0, wasted_bytes=0)
                      for k in ("top1", "static", "first_absent")}

    def observe(self, training, layer, previous, selected, old, size):
        context = (layer, previous)
        if training:
            self.transitions[context].update(selected)
            self.static[layer].update(selected)
            return
        base = self.static[layer]
        choices = self.transitions.get(context) or base
        # Freeze the prefix histogram. At decision time only the preceding
        # layer and the contents before this access are visible.
        rank = choices.most_common()
        candidates = {"top1": rank[0][0], "static": base.most_common(1)[0][0],
                      "first_absent": next((e for e,_ in rank if e not in old), None)}
        for name, expert in candidates.items():
            counts = self.stats[name]
            if expert is None:
                counts["skipped"] += 1
            elif expert in old:
                counts["resident_selected" if expert in selected else "resident_other"] += 1
            else:
                category = "useful" if expert in selected else "wasted"
                counts[category] += 1
                counts[category+"_bytes"] += size


def print_prefetch(result):
    positions = result["evaluation"]["positions"]
    for policy, stats in result["prefetch"].items():
        print(f"PREFETCH_SIM policy={policy} resident_selected={stats['resident_selected']} "
              f"resident_other={stats['resident_other']} skipped={stats['skipped']} "
              f"useful={stats['useful']} wasted={stats['wasted']} "
              f"eligible_mib_pos={stats['useful_bytes']/MIB/positions:.3f} "
              f"extra_mib_pos={stats['wasted_bytes']/MIB/positions:.3f}")


def batch_replay(rows, sizes, budget, warm, decay=False, width=2):
    """Independent model of the fixed-slot, top-eight-aware CUDA cache."""
    count = min(EXPERTS, budget//sum(sizes.values()))
    if count < TOPK or not 0 <= warm < len(rows):
        raise ValueError("insufficient batch cache or invalid split")
    remaining = budget-count*sum(sizes.values())
    capacity = [count]*LAYERS
    for layer in sorted(sizes, key=lambda i:(sizes[i],i)):
        if count < EXPERTS and remaining >= sizes[layer]:
            capacity[layer] += 1
            remaining -= sizes[layer]
    scores = [[0]*EXPERTS for _ in capacity] if decay else None
    recent = [[] for _ in capacity]
    evictions = waves = miss_groups = decode_waves = 0
    audit = PrefetchAudit() if warm else None
    results = []
    for pos,row in enumerate(rows):
        hits = 0
        missed = []
        for i in range(LAYERS):
            ids = [e for _,e in row[i*TOPK:(i+1)*TOPK]]
            old = recent[i]
            if i and audit:
                audit.observe(pos < warm, i, row[(i-1)*TOPK][1], ids, old, sizes[i])
            resident = [e for e in ids if e in old]
            missing = [e for e in ids if e not in old]
            combined = resident + missing + [e for e in old if e not in ids]
            if decay:
                if pos % 4 == 0:
                    scores[i] = [v//2 for v in scores[i]]
                for e in ids:
                    scores[i][e] += 256
                others = combined[TOPK:]
                keep = set(sorted(others, key=lambda e: -scores[i][e])[:capacity[i]-TOPK])
                recent[i] = ids + [e for e in others if e in keep]
            else:
                recent[i] = combined[:capacity[i]]
            evictions += len(combined)-len(recent[i])
            hits += len(resident)
            missed.append(len(missing)*sizes[i])
            miss_groups += bool(missing)
            groups = bool(resident) + (len(missing)+width-1)//width
            waves += groups
            if pos >= warm:
                decode_waves += groups
        results.append((hits,missed,evictions,0))
    used = sum(len(c)*sizes[i] for i,c in enumerate(recent))
    result = rollup(results, sizes, "decay4" if decay else "batch", budget, warm, 0, used, used)
    result.update(waves=waves, decode_waves=decode_waves, slots=capacity, miss_groups=miss_groups,
                  prefetch={name:dict(stats) for name,stats in audit.stats.items()} if audit else {})
    return result


def rollup(results, sizes, policy, budget, warm, staging, used, peak):
    def window(start):
        part = results[start:]
        count = len(part)
        volumes = sorted(sum(r[1]) for r in part)
        hits = sum(r[0] for r in part)
        accesses = count*LAYERS*TOPK
        layer_bytes = [sum(r[1][i] for r in part) for i in range(LAYERS)]
        return dict(positions=count, hits=hits, misses=accesses-hits, hit_pct=100*hits/accesses,
                    hit_bytes=count*TOPK*sum(sizes.values())-sum(volumes),
                    upload_bytes=sum(volumes), upload_mib_pos=sum(volumes)/MIB/count,
                    p95_mib_pos=volumes[math.ceil(0.95*count)-1]/MIB,
                    evictions=part[-1][2]-(results[start-1][2] if start else 0),
                    bypass=part[-1][3]-(results[start-1][3] if start else 0),
                    layer_upload_bytes=layer_bytes)
    return dict(policy=policy, budget_bytes=budget, staging_bytes=staging,
                final_bytes=used, global_peak_bytes=peak, full=window(0), evaluation=window(warm))


def expected_counts(result):
    actual = result["full"]
    return (result["budget_bytes"]//MIB, actual["positions"]*LAYERS, actual["hits"],
                actual["misses"], actual["evictions"], actual["hit_bytes"], actual["upload_bytes"],
                result["final_bytes"], result["global_peak_bytes"])


def verify(log, result):
    text = log.read_text()
    expected = expected_counts(result)
    matches = re.findall(r"^CUDA_EXPERT_TOTAL budget_mib=(\d+) layers=(\d+) hits=(\d+) misses=(\d+) "
                         r"evictions=(\d+) hit_bytes=(\d+) upload_bytes=(\d+) used_bytes=(\d+) peak_bytes=(\d+) ", text, re.M)
    if len(matches) != 5 or any(tuple(map(int, row)) != expected for row in matches):
        raise ValueError(f"native LRU replay differs from five GPU passes, replay={expected}")


def predict(rows, warm):
    # Diagnostic only. One candidate per next layer, using the previous
    # layer's leading expert. Train only on the prefix, compare to static top1.
    transition, static = defaultdict(Counter), defaultdict(Counter)
    correct = baseline = covered = total = 0
    for pos, row in enumerate(rows):
        for layer in range(1, LAYERS):
            i = layer*TOPK
            context = (layer, row[i-TOPK][1])
            selected = [k[1] for k in row[i:i+TOPK]]
            if pos < warm:
                transition[context].update(selected)
                static[layer].update(selected)
            else:
                choices = transition.get(context)
                covered += int(bool(choices))
                leader = static[layer].most_common(1)[0][0]
                candidate = choices.most_common(1)[0][0] if choices else leader
                correct += candidate in selected
                baseline += leader in selected
                total += 1
    return dict(predictions=total, context_known=covered, selected=correct, static_selected=baseline)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--model", type=Path, help="GGUF for a Q4TRACE1 trace")
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--warm", type=int, default=32)
    parser.add_argument("--budgets", type=int, nargs="+", default=[768,1024,1280])
    parser.add_argument("--verify", type=Path, help="native grouped forward.log at the first budget")
    parser.add_argument("--cost-us", type=Path, help="JSON array of 40 exposed costs per missing expert")
    parser.add_argument("--json", type=Path, help="new report file")
    args = parser.parse_args()
    if not 0 < args.warm < args.tokens or any(not 64 <= n <= 2048 for n in args.budgets):
        parser.error("require 0 < warm < tokens and 64..2048 MiB per budget")
    if args.json and args.json.exists():
        parser.error("choose a new report filename")
    costs = None
    if args.cost_us:
        costs = json.loads(args.cost_us.read_text())
        if not isinstance(costs, list) or len(costs) != LAYERS or not all(
                type(x) in (float, int) and math.isfinite(x) and x > 0 for x in costs):
            parser.error("expected 40 finite positive layer costs")
    sizes, rows, source = load(args.trace, args.tokens, args.model)
    if args.verify and source != "native":
        parser.error("--verify needs Mini-Strata Q4ROUTE1 routes")
    print(f"CACHE_REPLAY source={source} tokens={len(rows)} warm={args.warm} "
          f"eval={len(rows)-args.warm} cost={'external' if costs else 'byte_pressure'}")
    report = dict(source=source, tokens=len(rows), warm=args.warm, sizes=sizes, costs_us=costs,
                  verified=False, results=[], prediction=predict(rows, args.warm))
    for mib in dict.fromkeys(args.budgets):
        results = []
        for policy in POLICIES:
            result = replay(rows, sizes, policy, mib*MIB, args.warm, costs)
            if args.verify and not results and mib == args.budgets[0]:
                verify(args.verify, result)
                report["verified"] = True
                print("NATIVE_LRU_COUNTERS=PASS passes=5")
            results.append(result)
        if mib*MIB >= TOPK*sum(sizes.values()):
            results.append(batch_replay(rows, sizes, mib*MIB, args.warm))
            print(f"PREFETCH_BUDGET_MIB={mib}")
            print_prefetch(results[-1])
        report["results"].extend(results)
        full = results[0]["full"]
        print(f"LRU_FULL budget_mib={mib} hits={full['hits']} misses={full['misses']} "
              f"evictions={full['evictions']} upload_mib_pos={full['upload_mib_pos']:.3f}")
        baseline = results[0]["evaluation"]["upload_mib_pos"]
        print("EVAL policy      hit_pct   MiB/pos   p95_MiB   evictions   bypass   saved_MiB/pos")
        for r in sorted(results, key=lambda x:x["evaluation"]["upload_bytes"]):
            e = r["evaluation"]
            print(f"     {r['policy']:<11} {e['hit_pct']:7.2f} {e['upload_mib_pos']:9.3f} "
                  f"{e['p95_mib_pos']:9.3f} {e['evictions']:11} {e['bypass']:8} "
                  f"{baseline-e['upload_mib_pos']:+15.3f}")
    print("NEXT_LAYER_TOP1", *[f"{k}={v}" for k,v in report["prediction"].items()])
    print("Offline payload estimates only. No timing or speculative uploads.")
    if args.json:
        with args.json.open("x") as f:
            json.dump(report, f, indent=2, allow_nan=False)
            f.write("\n")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as exc:
        raise SystemExit(f"cache replay: {exc}") from exc
