"""Batched re-implementation of the authors' Sets2Sets training and decoding (Sets2Sets.py).

Their code updates the model one sample at a time. Here B samples go through the
same computation at once, so it can use the GPU. Unchanged:
  - the modules: their EncoderRNN_new / AttnDecoderRNN_new hold the parameters
    (weights and checkpoints stay interchangeable with their code);
  - the forward pass of their configuration (asserted in check_config): a set is
    the sum of its item embeddings; GRU encoder; decoder with attention over the
    MAX_LENGTH encoder outputs (zero-padded, softmax over all MAX_LENGTH positions,
    as theirs) and their history gating of the output distribution;
  - the loss of their train(): frequency-weighted squared error per decoded step
    (their set term is multiplied by labmda = 0), teacher forcing, at most
    MAX_TRAIN_STEPS steps; their reported loss = sample loss / (#future sets + 2);
  - Adam with their settings.
Changed:
  - one update per batch of B samples with the mean of their per-sample losses
    (B = 1 is their update; asserted in test_batched.py); histories / futures are
    padded to the longest in the batch and padded steps are masked out of the loss;
  - attention slots: as many as the decoder's attn layer has outputs. Their code
    uses MAX_LENGTH = 1000; TRAIN_EVAL_SETS2SETS builds the decoder with the window
    size W (max_length=W), as all baselines pad to W;
  - MASK_PADDING: attention slots beyond a sample's history are masked before the
    softmax, as SuTraN masks padded positions (their code gives them softmax weight
    with zero vectors). False reproduces their code (equivalence tests).
"""

import copy
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

import SETS2SETS.Sets2Sets as S2S

MASK_PADDING = True


def check_config():
    """The batched forward implements only the configuration their code runs with."""
    assert (S2S.use_embedding, S2S.use_linear_reduction, S2S.atten_decoder) == (1, 0, 1)
    assert (S2S.use_dropout, S2S.use_average_embedding, S2S.labmda) == (0, 1, 0)
    assert S2S.optimizer_option == 2 and S2S.num_layers == 1


def multi_hot(seqs, n_items, device):
    """[[set, ...], ...] -> (B, L, n_items) multi-hot, zero-padded, and the lengths (B,)."""
    L = max(len(s) for s in seqs)
    x = torch.zeros(len(seqs), L, n_items)
    for b, seq in enumerate(seqs):
        for t, items in enumerate(seq):
            x[b, t, torch.as_tensor(np.asarray(items, dtype=np.int64))] = 1.0
    return x.to(device), torch.tensor([len(s) for s in seqs])


def encode(encoder, decoder, hist, hist_len):
    """Encoder outputs (B, n_slots, H, zero-padded), final hidden (1, B, H), history record (B, V)
    and the attention mask (B, n_slots; None when MASK_PADDING is off), n_slots = decoder attn outputs."""
    n_slots = decoder.attn.out_features
    assert int(hist_len.max()) <= n_slots, "history longer than the decoder's attention slots"
    x = hist @ encoder.embedding.weight                                    # sum of item embeddings
    packed = pack_padded_sequence(x.transpose(0, 1), hist_len, enforce_sorted=False)
    out, hidden = encoder.gru(packed)
    out, _ = pad_packed_sequence(out, total_length=n_slots)
    history_record = hist.sum(1) / hist_len.to(hist.device).unsqueeze(1).float()
    slot_mask = None
    if MASK_PADDING:
        slot_mask = torch.arange(n_slots, device=hist.device) < hist_len.to(hist.device).unsqueeze(1)
    return out.transpose(0, 1), hidden, history_record, slot_mask


def decoder_step(decoder, inp, hidden, enc_out, history_record, value, res, slot_mask):
    """One step of their AttnDecoderRNN_new.forward for B samples; inp is the multi-hot input set."""
    emb = inp @ decoder.embedding.weight
    attn_logits = decoder.attn(torch.cat((emb, hidden[0]), 1))
    if slot_mask is not None:
        attn_logits = attn_logits.masked_fill(~slot_mask, float('-inf'))
    attn_weights = F.softmax(attn_logits, dim=1)
    attn_applied = torch.bmm(attn_weights.unsqueeze(1), enc_out)[:, 0]
    output = F.relu(decoder.attn_combine(torch.cat((emb, attn_applied), 1)))
    output, hidden = decoder.gru(output.unsqueeze(0), hidden)
    linear_output = decoder.out(output[0])
    return F.softmax(linear_output * (1 - res * value) + history_record * value, dim=1), hidden


def _gating(decoder, history_record):
    value = torch.sigmoid(decoder.attn_combine5(history_record))
    return value, (history_record != 0).float()


def sample_losses(encoder, decoder, histories, futures, weights, n_items, device, max_steps):
    """Their train() loss per sample (teacher forcing), its number of future sets, and the
    decoder outputs (B, T, V) of the decoded steps (for the equivalence test)."""
    hist, hist_len = multi_hot(histories, n_items, device)
    fut, fut_len = multi_hot(futures, n_items, device)
    enc_out, hidden, history_record, slot_mask = encode(encoder, decoder, hist, hist_len)
    value, res = _gating(decoder, history_record)
    steps = fut_len.clamp(max=max_steps).to(device)
    inp = hist[torch.arange(len(histories)), hist_len - 1]                 # last history set
    loss, outputs = torch.zeros(len(histories), device=device), []
    for t in range(int(steps.max())):
        p, hidden = decoder_step(decoder, inp, hidden, enc_out, history_record, value, res, slot_mask)
        loss = loss + (weights * (p - fut[:, t]) ** 2).sum(1) * (t < steps).float()
        outputs.append(p)
        inp = fut[:, t]                                                    # teacher forcing, as theirs
    return loss, fut_len.to(device), torch.stack(outputs, 1)


def make_optimizers(encoder, decoder, lr=S2S.learning_rate):
    """Adam with their settings (optimizer_option = 2); lr overridable for tuning."""
    kw = dict(lr=lr, betas=(0.9, 0.98), eps=1e-11, weight_decay=0)
    return torch.optim.Adam(encoder.parameters(), **kw), torch.optim.Adam(decoder.parameters(), **kw)


def train_step(encoder, decoder, optimizers, histories, futures, weights, n_items, device, max_steps):
    """One update with the mean of their per-sample losses; returns their reported losses."""
    for opt in optimizers:
        opt.zero_grad()
    loss, fut_len, _ = sample_losses(encoder, decoder, histories, futures, weights, n_items, device, max_steps)
    loss.mean().backward()
    for opt in optimizers:
        opt.step()
    return (loss.detach() / (fut_len + 2)).tolist()


def eval_losses(encoder, decoder, histories, futures, weights, n_items, device, max_steps, batch_size):
    """Their reported loss per sample (loss / (#future sets + 2)), without updating the model."""
    out = []
    with torch.no_grad():
        for i in range(0, len(histories), batch_size):
            loss, fut_len, _ = sample_losses(encoder, decoder, histories[i:i + batch_size],
                                             futures[i:i + batch_size], weights, n_items, device, max_steps)
            out += (loss / (fut_len + 2)).tolist()
    return out


def train(encoder, decoder, train_data, val_data, weights, n_items, device, n_epochs, batch_size, max_steps,
          lr=S2S.learning_rate):
    """Batched training; keeps the epoch with the lowest validation loss (their loss).

    train_data / val_data: (histories, futures), lists of lists of item-index sets
    (their data_chunk entries without the [-1] markers). Returns (best_epoch, val_losses);
    the modules hold the selected weights afterwards.
    """
    check_config()
    weights = torch.as_tensor(np.asarray(weights), dtype=torch.float32, device=device)
    optimizers = make_optimizers(encoder, decoder, lr)
    hist, fut = train_data
    best, val_losses = None, []
    for epoch in range(n_epochs):
        start = time.time()
        perm = np.random.permutation(len(hist))
        train_losses = []
        for i in range(0, len(perm), batch_size):
            idx = perm[i:i + batch_size]
            train_losses += train_step(encoder, decoder, optimizers, [hist[j] for j in idx], [fut[j] for j in idx],
                                       weights, n_items, device, max_steps)
        val_losses.append(float(np.mean(eval_losses(encoder, decoder, *val_data, weights, n_items, device,
                                                    max_steps, batch_size))))
        if best is None or val_losses[-1] < val_losses[best[0]]:
            best = (epoch, copy.deepcopy(encoder.state_dict()), copy.deepcopy(decoder.state_dict()))
        print(f"epoch {epoch}: train loss {np.mean(train_losses):.6f} | val loss {val_losses[-1]:.6f} "
              f"| {time.time() - start:.1f}s", flush=True)
    encoder.load_state_dict(best[1])
    decoder.load_state_dict(best[2])
    return best[0], val_losses


def decode(encoder, decoder, histories, n_items, end_idx, valid_mask, tau, max_steps, device, batch_size):
    """Batched version of TRAIN_EVAL_SETS2SETS.decode: per sample, the predicted future sets
    (sorted item indices); stop when END is the top item, no valid item passes tau * max,
    or after max_steps sets."""
    valid_mask = valid_mask.to(device)
    out = []
    with torch.no_grad():
        for i in range(0, len(histories), batch_size):
            chunk = histories[i:i + batch_size]
            hist, hist_len = multi_hot(chunk, n_items, device)
            enc_out, hidden, history_record, slot_mask = encode(encoder, decoder, hist, hist_len)
            value, res = _gating(decoder, history_record)
            inp = hist[torch.arange(len(chunk)), hist_len - 1]
            sets = [[] for _ in chunk]
            active = torch.ones(len(chunk), dtype=torch.bool, device=device)
            for _ in range(max_steps):
                p, hidden = decoder_step(decoder, inp, hidden, enc_out, history_record, value, res, slot_mask)
                top_v, top = p.max(1)
                chosen = (p >= tau * top_v.unsqueeze(1)) & valid_mask
                active &= (top != end_idx) & chosen.any(1)
                if not active.any():
                    break
                chosen_cpu = chosen.cpu()
                for b in active.nonzero().view(-1).tolist():
                    sets[b].append(chosen_cpu[b].nonzero().view(-1).tolist())
                inp = chosen.float()
            out += sets
    return out
