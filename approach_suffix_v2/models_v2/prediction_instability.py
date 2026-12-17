"""Prediction instability between two predictions of the same samples.

Used by the perturbation test: the same trained model predicts on the normal
test set (A) and on a test set whose prefixes have the tied events reordered
(B). A model that is invariant to the tie-breaking rule gives identical
predictions.

Identical copies: baselines/prediction_instability.py and
approach_suffix_v2/models_v2/prediction_instability.py.
"""

from partial_order_metrics import bucket_order_similarity


def _osa_distance(a, b):
    """Damerau-Levenshtein (optimal string alignment) distance."""
    n, m = len(a), len(b)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + cost)
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                d[i][j] = min(d[i][j], d[i - 2][j - 2] + cost)
    return d[n][m]


def dl_similarity(a, b):
    """1 - DL distance / max length (1.0 when both are empty)."""
    longest = max(len(a), len(b))
    return 1.0 if longest == 0 else 1.0 - _osa_distance(a, b) / longest


def instability(preds_a, preds_b):
    """Compare two aligned lists of predictions.

    Each prediction is (acts, nb_bits): the predicted activities until END and
    the new-bucket bits (nb_bits[0] is True; nb_bits[i] True opens a new bucket).

    Returns a dict with
      changed_share : fraction of samples whose activity sequence or bucket structure differs;
      bos_between   : mean BOS of prediction B against prediction A as reference;
      dls_between   : mean DL similarity between the two activity sequences.
    """
    assert len(preds_a) == len(preds_b) and len(preds_a) > 0
    changed, bos, dls = 0, 0.0, 0.0
    for (acts_a, nb_a), (acts_b, nb_b) in zip(preds_a, preds_b):
        acts_a, acts_b = [int(x) for x in acts_a], [int(x) for x in acts_b]
        nb_a, nb_b = [bool(x) for x in nb_a], [bool(x) for x in nb_b]
        changed += int(acts_a != acts_b or nb_a[1:] != nb_b[1:])
        bos += bucket_order_similarity(acts_b, nb_b, acts_a, nb_a)[2]
        dls += dl_similarity(acts_a, acts_b)
    n = len(preds_a)
    return {'changed_share': changed / n, 'bos_between': bos / n, 'dls_between': dls / n}
