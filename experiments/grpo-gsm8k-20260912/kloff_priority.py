"""Slice priority between the two KL-off RL-Zero runs (user 2026-10-19: "in this case where the other run is stopped, v6e-32 should
resume the first run because that first run has more progress").

The two runs (r1 rlzero-beta0-fp32-20261016, r2 rlzero-beta0-fp32-r2-20261019) share their board slices. The run with more measured
optimizer progress is the leader (tie: r1). While the leader's controller is live and the leader has no placement:
- the leader may launch on a slice assigned or reserved to the other run (borrow), if its layouts support that TPU;
- the other run does not launch on a TPU type the leader can use (it waits);
- a running non-leader on such a TPU hands its slice over after its next committed checkpoint (immediately if it has made no new
  optimizer step in that attempt), so no completed step is lost.
Other experiments' reservations are unaffected."""
import json, time
from pathlib import Path

G = Path(__file__).resolve().parent
RUNS = {'gemma4-26b-a4b-gsm8k-grpo-rlzero-beta0-fp32-20261016': G / 'rlzero-beta0-fp32-20261016',
        'gemma4-26b-a4b-gsm8k-grpo-rlzero-beta0-fp32-r2-20261019': G / 'rlzero-beta0-fp32-r2-20261019'}
ORDER = list(RUNS)
FRESH = 900   # a controller whose state is older than this is not live; nobody waits for it


def _state(e):
    try:
        return json.loads((RUNS[e] / 'controller-state.json').read_text())
    except Exception:
        return None


def _accelerators(e):
    """TPU types the run can currently launch on: its plan's layouts minus layouts its controller has disabled
    (review 2026-10-20: priority must use the same eligibility as launch selection)."""
    try:
        accs = json.loads((RUNS[e] / 'plan.json').read_text())['capacity_policy']['accelerators']
    except Exception:
        return []
    disabled = set(((_state(e) or {}).get('disabled_layouts') or {}))
    return [a for a in accs if a not in disabled]


def _placement(e):
    """Node name the run occupies or is staging on (None if neither)."""
    s = _state(e) or {}
    a = s.get('attempt')
    if a:
        return (a.get('node') or {}).get('name')
    if s.get('phase') in ('STAGING_DEPLOYMENT', 'STAGING_RUNTIME', 'INITIALIZING'):
        return s.get('target')
    return None


def _live(s):
    return bool(s) and time.time() - float(s.get('observed_at') or 0) < FRESH and s.get('phase') != 'TRAINING_COMPLETE'


def leader():
    """The sibling with the most measured optimizer progress among live controllers (tie: the earlier run)."""
    best = None
    for e in ORDER:
        s = _state(e)
        if not _live(s):
            continue
        key = (int(s.get('last_optimizer_step') or 0), -ORDER.index(e))
        if best is None or key > best[0]:
            best = (key, e)
    return best[1] if best else None


def waiting(e):
    """Live, with no placement and not staging one (Fable review 2026-10-20: a leader staging its own launch is not waiting)."""
    s = _state(e)
    return _live(s) and not s.get('attempt') and _placement(e) is None


def may_borrow(me, owner, accelerator, node_name=None):
    """`me` may take a slice that the sibling `owner` holds on the board or in a reservation:
    - the sibling is already placed elsewhere, so its other slices are idle capacity (2026-10-20: three idle shared slices sat unused
      while r2 waited); the slice it runs on is never taken (claims and the all-host idle proof prevent that); or
    - `me` leads, is waiting, and the sibling has no placement (user 2026-10-19 priority rule).
    A run that later needs a slice back as leader gets it at the borrower's next committed checkpoint (should_hand_over)."""
    if not (me in RUNS and owner in RUNS and owner != me and accelerator in _accelerators(me)):
        return False
    # Never the slice the sibling occupies or is staging on (review 2026-10-20: its chips can look idle while it installs).
    if node_name is None or _placement(owner) in (node_name, (node_name or '').split('/')[-1]):
        return False
    if (_state(owner) or {}).get('attempt'):
        return True
    return leader() == me and waiting(me)


def should_wait(me, accelerator):
    """`me` should not launch on this TPU type: the sibling leads, is waiting, and can use it."""
    lead = leader()
    return lead is not None and lead != me and waiting(lead) and accelerator in _accelerators(lead)


def should_hand_over(me, accelerator):
    """`me` is running on a TPU type the waiting leader can use: hand it over at the next safe point."""
    return should_wait(me, accelerator)
