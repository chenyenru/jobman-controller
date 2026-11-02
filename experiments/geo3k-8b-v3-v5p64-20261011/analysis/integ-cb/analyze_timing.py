"""Cross-host micro-step timing: per-phase host durations and which process dispatches each micro-step last.

micro_times per micro = [start, inputs_built, grad_dispatched (call returned), merged, end(next start)] (time.time()).
"""
import json,glob,collections,statistics as st
recs=collections.defaultdict(dict)  # (opt_step) -> process -> record
for f in sorted(glob.glob('micro-timing-*.jsonl')):
    for line in open(f):
        r=json.loads(line);recs[r['optimizer_step']][r['process']]=r
for step in sorted(recs):
    procs=recs[step]
    if len(procs)!=8:print('step',step,'only',sorted(procs));continue
    any_=next(iter(procs.values()));n=len(any_['micro_times'])
    dur=lambda r:r['applied_at']-r['update_started_at']
    print(f"\n== optimizer step {step}: {n} micro-steps, update wall {st.median(dur(r) for r in procs.values()):.1f} s (median over hosts); buckets {collections.Counter(any_['buckets'])}")
    phase=collections.defaultdict(list)
    late=collections.Counter();late_by=[];period=[]
    for k in range(n):
        T={p:procs[p]['micro_times'][k] for p in procs}
        for p,t in T.items():
            if len(t)==5:
                phase['inputs'].append(t[1]-t[0]);phase['dispatch'].append(t[2]-t[1]);phase['merge'].append(t[3]-t[2]);phase['probes+rest'].append(t[4]-t[3])
        d={p:t[2] for p,t in T.items()}  # grad dispatch returned
        s={p:t[1] for p,t in T.items()}  # ready to dispatch (inputs built)
        lp=max(s,key=s.get);late[lp]+=1;late_by.append(s[lp]-sorted(s.values())[-2])
        if k:period.append(st.median(T[p][0]-procs[p]['micro_times'][k-1][0] for p in procs))
    for ph,v in phase.items():print(f'  {ph:12s} median {st.median(v)*1e3:8.1f} ms  mean {st.mean(v)*1e3:8.1f} ms  p90 {sorted(v)[int(.9*len(v))]*1e3:8.1f} ms')
    print(f'  micro period median {st.median(period):.3f} s mean {st.mean(period):.3f} s')
    print(f'  last process ready-to-dispatch: {dict(late.most_common())}; lead over 2nd-last median {st.median(late_by)*1e3:.1f} ms, mean {st.mean(late_by)*1e3:.1f} ms')
    # per-process mean phase times
    for p in sorted(procs):
        ts=procs[p]['micro_times'];ok=[t for t in ts if len(t)==5]
        print(f"   proc {p}: inputs {st.mean(t[1]-t[0] for t in ok)*1e3:7.1f} dispatch {st.mean(t[2]-t[1] for t in ok)*1e3:7.1f} merge {st.mean(t[3]-t[2] for t in ok)*1e3:7.1f} probes+rest {st.mean(t[4]-t[3] for t in ok)*1e3:7.1f} ms; update check->apply {(procs[p]['applied_at']-procs[p]['checked_at'])*1e3:.0f} ms, last micro end->check {(procs[p]['checked_at']-ts[-1][-1])*1e3:.0f} ms")
