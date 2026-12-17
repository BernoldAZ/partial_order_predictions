"""PDFA over bucket symbols: ALERGIA learning (AALpy) and most-probable-suffix decoding.

AALpy's Markov chain ('mc') has no stop probabilities: the outgoing transition
probabilities of a state sum to 1. Every training sequence therefore ends with
an explicit END symbol, and P(stop | state) is the probability of the END
transition. Symbols are strings ("3|3|7") so that all outputs share one type.

Decoding predicts the most probable complete suffix (up to END), the standard
way to predict a whole string from a probabilistic automaton (MAP string). The
automaton is deterministic, so a suffix's probability is the product of its
transition probabilities, and the most probable one is the shortest path to END
with edge weights -log p (Dijkstra; exact). Greedy step-by-step decoding (most
probable next symbol) was replaced: on logs with repeating activities (Sepsis)
it cycles through loops where "repeat" is always likelier than END, and 82% of
the Sepsis predictions ran to the maximum length.
"""

import heapq
import math

from aalpy.learning_algs import run_Alergia

INIT = 'INIT'
END = 'END'


def sym(bucket):
    return '|'.join(str(a) for a in bucket)


def unsym(s):
    return tuple(int(a) for a in s.split('|'))


def learn(cases, eps=0.05):
    """ALERGIA on [INIT, bucket symbols..., END] per training case (AALpy default eps)."""
    data = [[INIT] + [sym(b) for b in case] + [END] for case in cases]
    return run_Alergia(data, automaton_type='mc', eps=eps)


def stats(model):
    return {'n_states': len(model.states),
            'n_transitions': sum(len(s.transitions) for s in model.states)}


def _step(state, symbol):
    for nxt, _ in state.transitions:
        if nxt.output == symbol:
            return nxt
    return None


def _walk(model, symbols):
    state = model.initial_state
    for s in symbols:
        state = _step(state, s)
        if state is None:
            return None
    return state


def most_probable_suffix(state):
    """Symbols of the most probable complete continuation from `state` (END excluded),
    or None if END cannot be reached. Dijkstra with -log p; ties: AALpy's transition order."""
    heap, tie, done = [(0.0, 0, state, [])], 1, set()
    while heap:
        cost, _, s, path = heapq.heappop(heap)
        if s is None:                               # reached END
            return path
        if s.state_id in done:
            continue
        done.add(s.state_id)
        for nxt, p in s.transitions:
            if p <= 0:
                continue
            if nxt.output == END:
                heapq.heappush(heap, (cost - math.log(p), tie, None, path))
            elif nxt.state_id not in done:
                heapq.heappush(heap, (cost - math.log(p), tie, nxt, path + [nxt.output]))
            tie += 1
    return None


def predict(model, prefix_buckets, max_events):
    """Predicted suffix (acts, new-bucket bits) for a prefix given as buckets.

    Prefixes end at a bucket boundary (the preprocessing cuts only there). The
    prefix symbols are run through the automaton; if it gets stuck, the longest
    suffix of the prefix accepted from the root is used instead (fallback). If
    nothing fits, the prediction is empty. From the reached state, the most
    probable complete suffix (most_probable_suffix) is predicted, cut at max_events.

    Returns (acts, bits, fallback) with fallback True if the full prefix was not used.
    """
    symbols = [sym(b) for b in prefix_buckets]
    for k in range(len(symbols)):
        state = _walk(model, symbols[k:])
        if state is not None:
            break
    else:
        return [], [], True

    acts, bits = [], []
    for symbol in most_probable_suffix(state) or []:
        bucket = list(unsym(symbol))[: max_events - len(acts)]
        acts += bucket
        bits += [True] + [False] * (len(bucket) - 1)
        if len(acts) >= max_events:
            break
    return acts, bits, k > 0
