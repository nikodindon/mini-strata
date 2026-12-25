import contextlib
import io
import tempfile
import unittest
from pathlib import Path

from test_qwen4_cache_replay import fixture
from qwen4_cache_replay import MIB,batch_replay,expected_counts,load
from qwen4_summarize_decode import FILES,summarize


class DecodeTest(unittest.TestCase):
    def make(self,n,single=False,free=None,wave3=False,top1=False,gdnreg=False):
        top1=top1 or gdnreg
        single=single or wave3 or top1 or free is not None
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        run=Path(tmp.name)
        prompt=list(range(32))
        (run/"tokens.ids").write_text(" ".join(map(str,prompt)))
        ids=list(range(40,40+n))
        if n<96:
            ids[-1]=200
        steps=n-1
        length=32+steps
        path=run/"native.f32.routes"
        fixture(path,length)
        sizes,rows,_=load(path,length,None)
        counts=expected_counts(batch_replay(rows,sizes,1024*MIB,0,decay=True))
        keys="budget_mib layers hits misses evictions hit_bytes upload_bytes used_bytes peak_bytes".split()
        lines=["GREEDY_BUDGET=96 prompt_tokens=32 stop_ids=200,"]
        for i,name in enumerate(FILES):
            b=i in (2,3)
            (run/(name+".generated.ids")).write_text(" ".join(map(str,ids)))
            lines.extend([f"FORWARD_RUN_BEGIN output={name} force_cpu=0","DECODE_LOGITS_OUTPUT=OFF","CACHE_DECAY4=1",
                          "GDN_KPACK enabled=1 q4=1","QSA_KPACK enabled=1 q4=1"])
            for j,x in enumerate(prompt+ids[:-1]):
                lines.append(f"TOKEN pos={j} id={x} argmax={ids[max(0,j-31)]} logit=1")
            lines.extend(f"GREEDY_TOKEN index={j} id={x}" for j,x in enumerate(ids))
            sec=4 if b else 5
            if free is not None:
                low,high=(1024,1152) if free==436 else (896,1024)
                budget=1024 if not i else high if b else low
                stats=batch_replay(rows,sizes,budget*MIB,0,decay=True)
                counts=expected_counts(stats)
                waves=stats["waves"]
                lines.extend([f"CACHE_SWEEP a={low} b={high} free_mib={free}",
                              f"GROUPED_STATS waves={waves} experts={320*length} routed_launches={3*waves}",
                              f"SHARED_SCHEDULE calls={40*length} before_wait={stats['miss_groups']}"])
            if top1:
                lines.append(f"HEAD_TOP1 compact={int(gdnreg or i in (0,2,3))} verified={length if i==0 else 0}")
            if gdnreg:
                lines.append(f"GDN_REG calls={30*length if not i or b else 0} checked={0 if i else 30*length}")
            if wave3 or top1:
                width=3 if wave3 and b else 2
                stats=batch_replay(rows,sizes,1024*MIB,0,decay=True,width=width)
                waves=stats["waves"]
                lines.extend([f"MISS_WIDTH={width}",
                              f"GROUPED_STATS waves={waves} experts={320*length} routed_launches={3*waves}",
                              f"SHARED_SCHEDULE calls={40*length} before_wait={stats['miss_groups']}"])
            if single:
                misses=counts[3]
                lines.extend([f"EXPERT_UPLOAD single={int(b or wave3 or top1 or free is not None)} calls={misses if b or wave3 or top1 or free is not None else 3*misses}",
                              f"OVERLAP_STATS independent={40*length} fallback=0 async_experts={misses} serial_experts=0"])
            lines.extend([f"GREEDY_TOTAL prompt_tokens=32 generated={n} decode_steps={steps} prefill_seconds=2 "
                          f"decode_seconds={sec} decode_tok_s={steps/sec} finish={'budget' if n==96 else 'eos'}",
                          f"MOE_ORDERED_IDS={320*length}", f"IQPACK enabled={int(b or single)} experts={320*length if b or single else 0}",
                          f"RESIDUAL_TIMING step_s=4 write_s=0 argmax_s=1 verified={0 if i else 80*length}",
                          "CUDA_EXPERT_TOTAL "+" ".join(f"{k}={v}" for k,v in zip(keys,counts))+" end",
                          f"FORWARD_RUN_END output={name}"])
        (run/"forward.log").write_text("\n".join(lines))
        return run

    def test_budget_and_stops(self):
        for n in (1,9,96):
            run=self.make(n)
            with contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(len(summarize(run)[1]),n)
            self.assertIn("first_token_eos" if n==1 else "gain_pct=25.00",out.getvalue())

    def test_single_copy(self):
        run=self.make(96,True)
        with contextlib.redirect_stdout(io.StringIO()) as out:
            summarize(run,True)
        self.assertIn("SINGLECOPY_ABBA",out.getvalue())
        log=run/"forward.log"
        text=log.read_text()
        for a,b in [("single=1","single=0"),("calls=","calls=9"),("fallback=0","fallback=1")]:
            log.write_text(text.replace(a,b,1))
            with self.assertRaises(ValueError):
                summarize(run,True)

    def test_sweep(self):
        for free in (436,301):
            run=self.make(96,free=free)
            with contextlib.redirect_stdout(io.StringIO()) as out:
                summarize(run,sweep=True)
            self.assertIn("SWEEP_ABBA",out.getvalue())
            log=run/"forward.log"
            text=log.read_text()
            for a,b in [("CACHE_SWEEP a=","CACHE_SWEEP a=9"),("single=1","single=0"),
                        ("waves=","waves=9"),("budget_mib=1024","budget_mib=1056")]:
                log.write_text(text.replace(a,b,1))
                with self.assertRaises(ValueError):
                    summarize(run,sweep=True)

    def test_wave3(self):
        run=self.make(96,wave3=True)
        with contextlib.redirect_stdout(io.StringIO()) as out:
            summarize(run,wave3=True)
        self.assertIn("WAVE3_ABBA",out.getvalue())
        log=run/"forward.log"
        text=log.read_text()
        for a,b in [("MISS_WIDTH=3","MISS_WIDTH=2"),("waves=","waves=9"),("single=1","single=0")]:
            log.write_text(text.replace(a,b,1))
            with self.assertRaises(ValueError):
                summarize(run,wave3=True)

    def test_top1(self):
        for n in (1,96):
            run=self.make(n,top1=True)
            with contextlib.redirect_stdout(io.StringIO()) as out:
                summarize(run,top1=True)
            self.assertIn("TOP1_CHECK",out.getvalue())
            if n==96:
                self.assertIn("TOP1_ABBA",out.getvalue())
            log=run/"forward.log"
            text=log.read_text()
            for a,b in [("compact=0","compact=1"),("logit=1","logit=2"),
                        ("compact=1 verified=","compact=1 verified=9"),("MISS_WIDTH=2","MISS_WIDTH=3")]:
                log.write_text(text.replace(a,b,1))
                with self.assertRaises(ValueError):
                    summarize(run,top1=True)

    def test_gdnreg(self):
        for n in (1,96):
            run=self.make(n,gdnreg=True)
            with contextlib.redirect_stdout(io.StringIO()) as out:
                summarize(run,gdnreg=True)
            self.assertIn("GDNREG_CHECK",out.getvalue())
            if n==96:
                self.assertIn("GDNREG_ABBA",out.getvalue())
            log=run/"forward.log"
            text=log.read_text()
            for a,b in [("compact=1","compact=0"),("GDN_REG calls=0","GDN_REG calls=1"),
                        (" checked="," checked=9"),("logit=1","logit=2")]:
                log.write_text(text.replace(a,b,1))
                with self.assertRaises(ValueError):
                    summarize(run,gdnreg=True)

    def test_bad_feedback(self):
        run=self.make(96)
        log=run/"forward.log"
        text=log.read_text()
        for a,b in [("pos=32 id=40","pos=32 id=41"),("decode_steps=95","decode_steps=96"),
                    ("argmax=41 ","argmax=49 "),("write_s=0","write_s=2"),("finish=budget","finish=eos")]:
            log.write_text(text.replace(a,b,1))
            with self.subTest(a=a), self.assertRaises(ValueError):
                summarize(run)
