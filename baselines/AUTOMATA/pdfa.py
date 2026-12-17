"""PDFA over bucket symbols: ALERGIA learning (AALpy) and greedy suffix decoding.

AALpy's Markov chain ('mc') has no stop probabilities: the outgoing transition
probabilities of a state sum to 1. Every training sequence therefore ends with
an explicit END symbol, and P(stop | state) is the probability of the END
transition. Symbols are strings ("3|3|7") so that all outputs share one type.
"""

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


def predict(model, prefix_buckets, max_events):
    """Predicted suffix (acts, new-bucket bits) for a prefix given as buckets.

    Prefixes end at a bucket boundary (the preprocessing cuts only there). The
    prefix symbols are run through the automaton; if it gets stuck, the longest
    suffix of the prefix accepted from the root is used instead (fallback). If
    nothing fits, the prediction is empty. Then the most probable next symbol is
    taken greedily (ties: AALpy's transition order) until END or max_events.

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
    while len(acts) < max_events and state.transitions:
        nxt, _ = max(state.transitions, key=lambda t: t[1])
        if nxt.output == END:
            break
        bucket = list(unsym(nxt.output))[: max_events - len(acts)]
        acts += bucket
        bits += [True] + [False] * (len(bucket) - 1)
        state = nxt
    return acts, bits, k > 0
