"""Sanity test: on 3 identical traces the automaton reproduces the suffix of every prefix.

Run from baselines/:  python3 -m AUTOMATA.test_pdfa
"""

from AUTOMATA.data import to_buckets
from AUTOMATA.pdfa import learn, predict
from partial_order_metrics import ges_exact_compute_sample, bucket_order_similarity


def test_identical_traces():
    acts = [1, 2, 3, 4, 4, 5]                    # buckets: {1} {2,3} {4,4} {5}
    bits = [True, True, False, True, False, True]
    model = learn([to_buckets(acts, bits)] * 3)
    for k in [i for i in range(1, len(acts) + 1) if i == len(acts) or bits[i]]:  # cuts at bucket ends
        prefix = to_buckets(acts[:k], bits[:k])
        p_acts, p_bits, fallback = predict(model, prefix, max_events=10)
        t_acts, t_bits = acts[k:], bits[k:]
        assert not fallback
        assert (p_acts, p_bits) == (t_acts, t_bits), (k, p_acts, p_bits, t_acts, t_bits)
        args = (p_acts, p_bits, t_acts, t_bits)
        assert bucket_order_similarity(*args)[2] == 1.0 and ges_exact_compute_sample(args) == 1.0, k
    print("ok: suffix reproduced for every prefix, BOS = GES = 1")


if __name__ == "__main__":
    test_identical_traces()
