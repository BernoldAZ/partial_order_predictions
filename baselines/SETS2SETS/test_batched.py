"""Equivalence of the batched Sets2Sets (batched.py) with the authors' per-sample code.

Run from baselines/:  python3 -m SETS2SETS.test_batched
"""

import copy
import random

import numpy as np
import torch

import SETS2SETS.Sets2Sets as S2S
from SETS2SETS import batched

N_ACT, END = 8, 8          # items 0..7 = activities, 8 = END
N_ITEMS = N_ACT + 3        # their output size: dictionary size + 2
TOL = 1e-5


class _NoStep:
    """Optimizer stand-in: lets their train() compute the loss without updating the model."""
    def zero_grad(self):
        pass

    def step(self):
        pass


def per_sample_decode(encoder, decoder, history, output_size, end_idx, valid_idx, tau, max_steps):
    """Reference decoding with their per-sample modules, as their decoding_next_k_step
    (same encoder pass and decoder calls) with our END stop and tau threshold."""
    with torch.no_grad():
        encoder_hidden = encoder.initHidden()
        input_length = len(history)
        encoder_outputs = torch.zeros(S2S.MAX_LENGTH, encoder.hidden_size)
        history_record = np.zeros(output_size)
        for ei in range(1, input_length - 1):
            for ele in history[ei]:
                history_record[ele] += 1
        history_record = history_record / (input_length - 2)
        for ei in range(1, input_length - 1):
            encoder_output, encoder_hidden = encoder(history[ei], encoder_hidden)
            encoder_outputs[ei - 1] = encoder_output[0][0]
        decoder_input = history[input_length - 2]
        decoder_hidden = last_hidden = encoder_hidden
        sets = []
        for _ in range(max_steps):
            out, decoder_hidden, _ = decoder(decoder_input, decoder_hidden, encoder_outputs,
                                             history_record, last_hidden)
            scores = out[0]
            top = int(scores.argmax())
            if top == end_idx:
                break
            chosen = [i for i in (scores >= tau * scores[top]).nonzero().view(-1).tolist() if i in valid_idx]
            if not chosen:
                break
            sets.append(chosen)
            decoder_input = chosen
    return sets


def _random_set(rng):
    return np.sort(rng.choice(N_ACT, size=rng.integers(1, 4), replace=False))


def _samples(rng, n):
    """Their data_chunk entries: [[-1], set, ..., [-1]]; futures end with {END}."""
    hist = [[[-1]] + [_random_set(rng) for _ in range(rng.integers(1, 7))] + [[-1]] for _ in range(n)]
    fut = [[[-1]] + [_random_set(rng) for _ in range(rng.integers(0, 6))] + [np.array([END])] + [[-1]]
           for _ in range(n)]
    return hist, fut


def _models(seed, max_length=S2S.MAX_LENGTH):
    torch.manual_seed(seed)
    enc = S2S.EncoderRNN_new(N_ITEMS, S2S.hidden_size, S2S.num_layers)
    dec = S2S.AttnDecoderRNN_new(S2S.hidden_size, N_ITEMS, S2S.num_layers, dropout_p=0.1, max_length=max_length)
    return enc, dec


def _strip(chunk):
    return [s[1:-1] for s in chunk]


def test_loss_and_padding():
    """Per-sample loss = their train() loss; a sample's loss and outputs do not depend on its batch."""
    rng = np.random.default_rng(0)
    hist, fut = _samples(rng, 12)
    weights = rng.uniform(0.5, 3.0, N_ITEMS)
    enc, dec = _models(0)
    crit = S2S.custom_MultiLabelLoss_torch()
    theirs = [S2S.train(h, f, enc, dec, weights, _NoStep(), _NoStep(), crit, N_ITEMS, 0) for h, f in zip(hist, fut)]
    w = torch.tensor(weights, dtype=torch.float32)
    with torch.no_grad():
        loss, fut_len, out_all = batched.sample_losses(enc, dec, _strip(hist), _strip(fut), w, N_ITEMS, 'cpu',
                                                       S2S.MAX_TRAIN_STEPS)
        ours = (loss / (fut_len + 2)).tolist()
        assert np.allclose(theirs, ours, atol=TOL), (theirs, ours)
        for i in range(len(hist)):               # alone vs. in the mixed batch
            loss_1, _, out_1 = batched.sample_losses(enc, dec, _strip(hist[i:i + 1]), _strip(fut[i:i + 1]), w,
                                                     N_ITEMS, 'cpu', S2S.MAX_TRAIN_STEPS)
            T = out_1.shape[1]
            assert torch.allclose(loss_1[0], loss[i], atol=TOL)
            assert torch.allclose(out_1[0], out_all[i, :T], atol=TOL)
    print(f"ok: batched loss = their train() loss for {len(hist)} samples; padding does not change a sample")


def test_update_batch_of_one():
    """One batched update with B = 1 = one update of their train()."""
    rng = np.random.default_rng(1)
    hist, fut = _samples(rng, 3)
    weights = rng.uniform(0.5, 3.0, N_ITEMS)
    enc_a, dec_a = _models(1)
    enc_b, dec_b = copy.deepcopy(enc_a), copy.deepcopy(dec_a)
    opt_a = batched.make_optimizers(enc_a, dec_a)
    opt_b = batched.make_optimizers(enc_b, dec_b)
    crit = S2S.custom_MultiLabelLoss_torch()
    w = torch.tensor(weights, dtype=torch.float32)
    for h, f in zip(hist, fut):                  # three consecutive updates
        S2S.train(h, f, enc_a, dec_a, weights, opt_a[0], opt_a[1], crit, N_ITEMS, 0)
        batched.train_step(enc_b, dec_b, opt_b, [h[1:-1]], [f[1:-1]], w, N_ITEMS, 'cpu', S2S.MAX_TRAIN_STEPS)
    for (name, p_a), p_b in zip(list(enc_a.named_parameters()) + list(dec_a.named_parameters()),
                                list(enc_b.parameters()) + list(dec_b.parameters())):
        assert torch.allclose(p_a, p_b, atol=TOL), name
    print("ok: batched update with B = 1 = their per-sample update (3 steps)")


def test_decode():
    """Batched decoding = per-sample decoding with their modules for the same weights and tau."""
    rng = np.random.default_rng(2)
    hist, _ = _samples(rng, 20)
    enc, dec = _models(2)
    with torch.no_grad():                        # sharper outputs than at init, so tau matters
        dec.out.weight.mul_(20)
    valid_idx = set(range(N_ACT))
    valid_mask = torch.zeros(N_ITEMS, dtype=torch.bool)
    valid_mask[list(valid_idx)] = True
    n_sets = 0
    for tau in (0.1, 0.5, 0.9):
        theirs = [per_sample_decode(enc, dec, h, N_ITEMS, END, valid_idx, tau, 6) for h in hist]
        ours = batched.decode(enc, dec, _strip(hist), N_ITEMS, END, valid_mask, tau, 6, 'cpu', 7)
        assert theirs == ours, (tau, theirs, ours)
        n_sets += sum(len(s) for s in ours)
    print(f"ok: batched decoding = per-sample decoding ({n_sets} predicted sets over 3 tau values)")


def test_masked_window_slots():
    """Our setting (W slots, padding masked): a sample's outputs do not depend on its batch, padded
    slots get no attention, and it trains (finite loss, parameters change)."""
    batched.MASK_PADDING = True
    rng = np.random.default_rng(3)
    hist, fut = _samples(rng, 12)
    W = 8
    enc, dec = _models(3, max_length=W)
    w = torch.ones(N_ITEMS)
    with torch.no_grad():
        loss, _, out_all = batched.sample_losses(enc, dec, _strip(hist), _strip(fut), w, N_ITEMS, 'cpu', W)
        for i in range(len(hist)):
            loss_1, _, out_1 = batched.sample_losses(enc, dec, _strip(hist[i:i + 1]), _strip(fut[i:i + 1]), w,
                                                     N_ITEMS, 'cpu', W)
            assert torch.allclose(loss_1[0], loss[i], atol=TOL)
            assert torch.allclose(out_1[0], out_all[i, :out_1.shape[1]], atol=TOL)
        hist_t, hist_len = batched.multi_hot(_strip(hist), N_ITEMS, 'cpu')
        enc_out, hidden, _, slot_mask = batched.encode(enc, dec, hist_t, hist_len)
        logits = dec.attn(torch.cat((torch.zeros(len(hist), S2S.hidden_size), hidden[0]), 1))
        weights = torch.softmax(logits.masked_fill(~slot_mask, float('-inf')), 1)
        assert float(weights[~slot_mask].abs().max()) == 0.0
    before = [p.clone() for p in dec.parameters()]
    batched.train_step(enc, dec, batched.make_optimizers(enc, dec), _strip(hist), _strip(fut), w, N_ITEMS, 'cpu', W)
    assert torch.isfinite(loss).all() and any(not torch.equal(a, b) for a, b in zip(before, dec.parameters()))
    valid_mask = torch.zeros(N_ITEMS, dtype=torch.bool)
    valid_mask[:N_ACT] = True
    with torch.no_grad():
        dec.out.weight.mul_(20)
    for tau in (0.1, 0.5, 0.9):
        together = batched.decode(enc, dec, _strip(hist), N_ITEMS, END, valid_mask, tau, 6, 'cpu', 12)
        alone = [batched.decode(enc, dec, _strip(hist[i:i + 1]), N_ITEMS, END, valid_mask, tau, 6, 'cpu', 1)[0]
                 for i in range(len(hist))]
        assert together == alone, tau
    print("ok: W slots + masked padding: training outputs and decoding batch-independent, "
          "no attention on padding, trains")


if __name__ == "__main__":
    random.seed(0)
    S2S.use_cuda = False
    S2S.MAX_TRAIN_STEPS = 100
    batched.MASK_PADDING = False   # their code: MAX_LENGTH slots, padding not masked
    test_loss_and_padding()
    test_update_batch_of_one()
    test_decode()
    test_masked_window_slots()
