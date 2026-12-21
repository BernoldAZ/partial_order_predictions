"""Module containing the entire pipeline to train and evaluate the 
ED-LSTM benchmark. 
"""
import pandas as pd 
import numpy as np 
import torch 
from torch.utils.data import TensorDataset, DataLoader
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from partial_order_metrics import ges_exact_compute_sample, bucket_order_similarity

GES_WORKERS = 4  # processes for the per-sample exact GES (one CBC ILP each)




def load_checkpoint(model, path_to_checkpoint, train_or_eval, lr):
    """Loads already trained model into memory with the 
    learned weights, as well as the optimizer in its 
    state when saving the model.

    https://pytorch.org/tutorials/recipes/recipes/saving_and_loading_a_general_checkpoint.html 

    Parameters
    ----------
    model : instance of the CRTP Transformer
        Should just be initialized with the correct initialization 
        arguments, like you would have done in the beginning. 
    path_to_checkpoint : string
        Exact path where the checkpoint is stored on disk. 
    train_or_eval : str, {'train', 'eval'}
        Indicating whether you want to resume training ('train') with the 
        loaded model, or you want to evaluate it ('eval'). The layers of 
        the model will be returned in the appropriate mode. 
    lr : float 
        Learning rate of the optimizer last used for training. 
    
    Returns
    -------
    model : ...
        With trained weights loaded. 
    optimizer : ... 
        With correct optimizer state loaded. 
    final_epoch_trained : int 
        Number of final epoch that the model is trained for. 
        If you want to resume training with the loaded model, 
        start from start_epoch = final_epoch_trained + 1. 
    final_loss : ... 
        Last loss of last epoch. Don't think you need it for resuming 
        training. 
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # device = torch.device('cpu')
    print(device)

    if (train_or_eval!= 'train') and (train_or_eval!= 'eval'):
        print("train_or_eval argument should be either 'train' or 'eval'.")
        return -1, -1, -1, -1

    checkpoint = torch.load(path_to_checkpoint)
    # Loading saved weights of the model
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    # Loading saved state of the optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0001)
    # optimizer = torch.optim.NAdam(model.parameters(), lr=lr)
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    # Loading number of last epoch that the saved model was trained for. 
    final_epoch_trained = checkpoint['epoch:']
    # Last loss of the trained model. 
    final_loss = checkpoint['loss']

    if train_or_eval == 'train':
        model.train()
    else: 
        model.eval()
        
    return model, optimizer, final_epoch_trained, final_loss


def train_eval(log_name,
               tss_index,
               run_id=1,
               results_dir=None,
               do_train=True,
               do_eval=True,
               eval_split='test',
               test_variant=None,
               hparams=None):
    """Training and automatically evaluating the ED-LSTM benchmark
    model with the parameters used in the SuTraN paper.

    Parameters
    ----------
    log_name : str
        Name of the event log on which the model is trained. Should be
        the same string as the one specified for the `log_name` parameter
        of the `log_to_tensors()` function in the
        `Preprocessing\from_log_to_tensors.py` module.
    tss_index : int
        Zero-based index at which the time since start (tss) prefix
        event feature was stored in the original, fully data-aware
        datasets. The time since previous event (tsp) prefix event
        feature is stored at index `tss_index+1`. These two time related
        features are the only numerical prefix event features retained
        in the non data-aware benchmark models, and their indices are
        therefore needed to retrieve these two features.
    run_id : int
        Run identifier used to set the random seed, ensuring each
        repetition trains with a different initialization. (default: 1)
    eval_split : {'test', 'val'}
        Set on which the final inference runs. 'test' (default) runs the
        full test-set evaluation. 'val' only writes the validation-set
        predictions to VAL_SET_RESULTS/ (used to calibrate the bucketing
        threshold without test data) and returns.
    test_variant : {None, 'prefixflip', 'prefixrandom'}
        If set, the test set is read from test_tensordataset_<variant>.pt
        (create_perturbed_test_data.py: tied prefix events reordered, labels
        identical) and the results go to TEST_SET_RESULTS_<variant>/.
        Default None: the normal test set.
    hparams : dict or None
        Hyperparameter overrides used by tune_baselines.py (keys: d_model,
        n_layers, dropout, lr, batch_size, num_epochs). Default None: the
        values below.
    """

    def load_dict(path_name):
        with open(path_name, 'rb') as file:
            loaded_dict = pickle.load(file)
        
        return loaded_dict


    # -----------------
    temp_string = log_name + '_cardin_dict.pkl'
    temp_path = os.path.join('results_per_log', log_name, temp_string)
    cardinality_dict = load_dict(temp_path)
    num_activities = cardinality_dict['concept:name'] + 2
    print(num_activities)

    # cardinality list prefix categoricals 
    temp_string = log_name + '_cardin_list_prefix.pkl'
    temp_path = os.path.join('results_per_log', log_name, temp_string)
    cardinality_list_prefix = load_dict(temp_path)

    temp_string = log_name + '_cardin_list_suffix.pkl'
    temp_path = os.path.join('results_per_log', log_name, temp_string)
    # cardinality list suffix categoricals
    cardinality_list_suffix = load_dict(temp_path)

    temp_string = log_name + '_num_cols_dict.pkl'
    temp_path = os.path.join('results_per_log', log_name, temp_string)
    # To retrieve the number of numerical featrues in the prefix and suffix events respectively 
    num_cols_dict = load_dict(temp_path)

    temp_string = log_name + '_cat_cols_dict.pkl'
    temp_path = os.path.join('results_per_log', log_name, temp_string)
    cat_cols_dict = load_dict(temp_path)

    temp_string = log_name + '_train_means_dict.pkl'
    temp_path = os.path.join('results_per_log', log_name, temp_string)
    train_means_dict = load_dict(temp_path)

    temp_string = log_name + '_train_std_dict.pkl'
    temp_path = os.path.join('results_per_log', log_name, temp_string)

    train_std_dict = load_dict(temp_path)

    mean_std_ttne = [train_means_dict['timeLabel_df'][0], train_std_dict['timeLabel_df'][0]]
    mean_std_tsp = [train_means_dict['suffix_df'][1], train_std_dict['suffix_df'][1]]
    mean_std_tss = [train_means_dict['suffix_df'][0], train_std_dict['suffix_df'][0]]
    # mean_std_tss_pref = [train_means_dict['prefix_df'][5], train_std_dict['prefix_df'][5]]
    # mean_std_tsp_pref = [train_means_dict['prefix_df'][6], train_std_dict['prefix_df'][6]]
    mean_std_rrt = [train_means_dict['timeLabel_df'][1], train_std_dict['timeLabel_df'][1]]
    num_numericals_pref = len(num_cols_dict['prefix_df'])
    num_numericals_suf = len(num_cols_dict['suffix_df'])

    num_categoricals_pref, num_categoricals_suf = len(cat_cols_dict['prefix_df']), len(cat_cols_dict['suffix_df'])


    # Tunable hyperparameters (tune_baselines.py); `hparams` overrides these defaults
    hp = dict(hparams or {})
    _unknown = set(hp) - {'d_model', 'n_layers', 'dropout', 'lr', 'batch_size', 'num_epochs'}
    assert not _unknown, f"unknown hparams: {_unknown}"
    dropout = hp.get('dropout', 0.2)
    batch_size = hp.get('batch_size', 64)
    n_layers = hp.get('n_layers', 2)


    # specifying path results and callbacks 
    backup_path = results_dir or os.path.join('results_per_log', log_name, "ED_LSTM_results")
    os.makedirs(backup_path, exist_ok=True)


    # Loading train, validation and test sets 
    # Training set 
    temp_path = os.path.join('results_per_log', log_name, 'train_tensordataset.pt')
    train_dataset = torch.load(temp_path)

    # Validation set
    temp_path = os.path.join('results_per_log', log_name, 'val_tensordataset.pt')
    val_dataset = torch.load(temp_path)

    # Test set 
    assert test_variant is None or eval_split == 'test'
    test_file = 'test_tensordataset.pt' if test_variant is None else f'test_tensordataset_{test_variant}.pt'
    temp_path = os.path.join('results_per_log', log_name, test_file)
    test_dataset = torch.load(temp_path)

    # For the prefix event token features: slice out only 
    # the activity label, as well as the two time 
    # features (time since start and time since previous)
    # tsp_index = tss_index+1
    # train_dataset = (train_dataset[num_categoricals_pref-1], ) + (train_dataset[num_categoricals_pref][:, :, -2:],) + train_dataset[num_categoricals_pref+1:]

    # test_dataset = (test_dataset[num_categoricals_pref-1], ) + (test_dataset[num_categoricals_pref][:, :, -2:],) + test_dataset[num_categoricals_pref+1:]

    # val_dataset = (val_dataset[num_categoricals_pref-1], ) + (val_dataset[num_categoricals_pref][:, :, -2:],) + val_dataset[num_categoricals_pref+1:]
    exclusive_bound = tss_index+2
    train_dataset = (train_dataset[num_categoricals_pref-1], ) + (train_dataset[num_categoricals_pref][:, :, tss_index:exclusive_bound],) + train_dataset[num_categoricals_pref+1:]

    test_dataset = (test_dataset[num_categoricals_pref-1], ) + (test_dataset[num_categoricals_pref][:, :, tss_index:exclusive_bound],) + test_dataset[num_categoricals_pref+1:]

    val_dataset = (val_dataset[num_categoricals_pref-1], ) + (val_dataset[num_categoricals_pref][:, :, tss_index:exclusive_bound],) + val_dataset[num_categoricals_pref+1:]

    # Converting the data format needed for the ED-LSTM benchmark 
    from LSTM_seq2seq.convert_tensordata import convert_to_lstm_data
    train_dataset = convert_to_lstm_data(train_dataset, outcome_bool=False,
                                        num_categoricals_pref=1, 
                                        num_numericals_pref=2)

    val_dataset = convert_to_lstm_data(val_dataset, outcome_bool=False,
                                        num_categoricals_pref=1, 
                                        num_numericals_pref=2)

    test_dataset = convert_to_lstm_data(test_dataset, outcome_bool=False,
                                        num_categoricals_pref=1, 
                                        num_numericals_pref=2)

    # Creating TensorDataset for the training set 
    train_dataset = TensorDataset(*train_dataset)

    # Setting up GPU 
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)


    # Initializing model 
    import random
    # Set a seed value
    seed_value = run_id

    # Set Python random seed
    random.seed(seed_value)

    # Set NumPy random seed
    np.random.seed(seed_value)

    # Set PyTorch random seed
    torch.manual_seed(seed_value)

    # If you are using CUDA (GPU)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed_value)
        torch.cuda.manual_seed_all(seed_value)  # if you are using multi-GPU.
        # Additional settings
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    # Import Benchmark model 
    from LSTM_seq2seq.enc_dec_lstm import EncDecLSTM_no_context

    d_model = hp.get('d_model', 128)
    model = EncDecLSTM_no_context(num_activities=num_activities, 
                        d_model=d_model, 
                        n_layers=n_layers,
                        dropout=dropout)


    # Assign to GPU 
    model.to(device)

    # Initializing optimizer and learning rate scheduler 
    decay_factor = 0.96
    lr = hp.get('lr', 0.0002)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0001)
    lr_scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer=optimizer, gamma=decay_factor)

    
    # Training procedure 
    from LSTM_seq2seq.train_procedure import train_model
    start_epoch = 0
    num_epochs = hp.get('num_epochs', 200)
    num_classes = num_activities 
    batch_interval = 800

    if do_train:
        _train_start = time.time()
        train_model(model,
                    optimizer,
                    train_dataset,
                    val_dataset,
                    start_epoch,
                    num_epochs,
                    num_classes,
                    batch_interval,
                    backup_path,
                    # num_categoricals_pref,
                    1,
                    mean_std_ttne,
                    mean_std_tsp,
                    mean_std_tss,
                    mean_std_rrt,
                    batch_size,
                    patience=24,
                    lr_scheduler_present=True,
                    lr_scheduler=lr_scheduler,
                    best_MAE_ttne = 1e9,
                    best_DL_sim = -1,
                    best_MAE_rrt = 1e9,
                    max_norm = 2.)
        training_time = time.time() - _train_start


        # Re-initializing new model after training to load best callback
        model = EncDecLSTM_no_context(num_activities=num_activities,
                            d_model=d_model,
                            n_layers=n_layers,
                            dropout=dropout)

        # Assign to GPU
        model.to(device)

        # Specifying path of csv in which the training and validation results
        # of every epoch are stored.
        final_results_path = os.path.join(backup_path, 'backup_results.csv')

        # Determining best epoch based on the validation
        # scores for RRT and Activity Suffix prediction
        df = pd.read_csv(final_results_path)
        dl_col = 'Activity suffix: 1-DL (validation)'
        rrt_col = 'RRT - mintues MAE validation'
        df['rrt_rank_val'] = df[rrt_col].rank(method='min').astype(int)
        df['dl_rank_val'] = df[dl_col].rank(method='min', ascending=False).astype(int)
        df['summed_rank_val'] = df['rrt_rank_val'] + df['dl_rank_val']

        # Retrieving the row with the best general performance
        row_with_lowest_loss = df.loc[df['summed_rank_val'].idxmin()]
        # Retrieve the value of the 'epoch' column for that row
        epoch_value = row_with_lowest_loss['epoch']

        # The models are stored with the string underneath
        best_epoch_string = 'model_epoch_{}.pt'.format(int(epoch_value))
        best_epoch_path = os.path.join(backup_path, best_epoch_string)

        # Loadd best model into memory again
        model, _, _, _ = load_checkpoint(model, path_to_checkpoint=best_epoch_path, train_or_eval='eval', lr=0.002)
        model.to(device)
        model.eval()

        # Persist a stable copy of the trained model for later do_train=False runs
        torch.save(model.state_dict(), os.path.join(backup_path, 'trained_model.pt'))
    else:
        training_time = 0.0
        _ckpt = os.path.join(backup_path, 'trained_model.pt')
        if not os.path.isfile(_ckpt):
            raise FileNotFoundError(
                f"do_train=False but no saved model at {_ckpt}")
        model.load_state_dict(torch.load(_ckpt, map_location=device))
        model.to(device)
        model.eval()

    # Running final inference on test set 
    from LSTM_seq2seq.inference_procedure import inference_loop

    # Initializing directory for final test set results 
    results_path = os.path.join(backup_path, "TEST_SET_RESULTS" if eval_split == 'test' else "VAL_SET_RESULTS")
    if test_variant is not None:
        results_path += f"_{test_variant}"
    os.makedirs(results_path, exist_ok=True)

    _test_start = time.time()
    inf_results, inference_time, evaluation_time = inference_loop(model,
                                 test_dataset if eval_split == 'test' else val_dataset,
                                 1, # num_categoricals_pref
                                 mean_std_ttne,
                                 mean_std_tsp,
                                 mean_std_tss,
                                 mean_std_rrt,
                                 results_path=results_path,
                                 val_batch_size=2048,
                                 do_eval=do_eval,
                                 return_timing=True)
    testing_time = time.time() - _test_start

    if eval_split == 'val':
        print("Validation-set predictions written to {}".format(results_path))
        return

    if not do_eval:
        with open(os.path.join(results_path, 'inference_time.pkl'), 'wb') as _f:
            pickle.dump({"log": log_name, "model": "ED_LSTM", "run_id": run_id,
                         "training_time": training_time,
                         "inference_time": inference_time}, _f)
        print("Inference time (s): {} -- written to {}".format(inference_time, results_path))
        return


    avg_MAE_ttne_stand, avg_MAE_ttne_minutes = inf_results[:2]
    avg_dam_lev, percentage_too_early, percentage_too_late = inf_results[2:5]
    percentage_correct, mean_absolute_length_diff, mean_too_early, mean_too_late, avg_MAE_rrt_sum_minutes = inf_results[5:10]

    # Printing averaged results 
    print("Avg MAE TTNE prediction validation set: {} (standardized) ; {} (minutes)'".format(avg_MAE_ttne_stand, avg_MAE_ttne_minutes))
    # print("Avg MAE Type 2 TTNE prediction validation set: {} (standardized) ; {} (minutes)'".format(avg_MAE2_stand, avg_MAE2_minutes))
    # print("Avg Cross Entropy acitivty suffix prediction validation set: {}".format(avg_inference_CE))
    print("Avg 1-(normalized) DL distance acitivty suffix prediction validation set: {}".format(avg_dam_lev))
    print("Percentage of suffixes predicted to END: too early - {} ; right moment - {} ; too late - {}".format(percentage_too_early, percentage_correct, percentage_too_late))
    print("Too early instances - avg amount of events too early: {}".format(mean_too_early))
    print("Too late instances - avg amount of events too late: {}".format(mean_too_late))
    print("Avg absolute amount of events predicted too early / too late: {}".format(mean_absolute_length_diff))
    # if remaining_runtime_head: 
    print("Avg MAE RRT prediction validation set:  {} (minutes)'".format(avg_MAE_rrt_sum_minutes))


    # Retrieving and storing dictionary of the metrics averaged over all 
    # test set instances (prefix-suffix pairs)
    avg_results_dict = {"MAE TTNE minutes" : avg_MAE_ttne_minutes,
                        "DL sim" : avg_dam_lev,
                        "MAE RRT minutes" : avg_MAE_rrt_sum_minutes,
                        "training_time" : training_time,
                        "testing_time" : testing_time,
                        "inference_time" : inference_time,
                        "evaluation_time" : evaluation_time,
                        "num_trainable_params" : sum(p.numel() for p in model.parameters() if p.requires_grad)}
    # ── Next-act and concurrent-subset metrics ──────────────────────────────
    from sklearn.metrics import accuracy_score, f1_score as _f1_score
    _acts    = torch.load(os.path.join(results_path, 'suffix_acts_decoded.pt'))
    _labels  = torch.load(os.path.join(results_path, 'labels.pt'))
    _act_lbl = _labels[-1]
    def _nap(pred, gt):
        p, g = pred.numpy(), gt.numpy()
        return (float(accuracy_score(g, p)),
                float(_f1_score(g, p, average='weighted', zero_division=0)))
    next_acc, next_f1 = _nap(_acts[:, 0], _act_lbl[:, 0])
    avg_results_dict.update({
        'next_act_accuracy':   round(next_acc, 6),
        'next_act_f1_weighted': round(next_f1,  6),
    })
    _nb_labels = torch.load(
        os.path.join('results_per_log', log_name, 'test_new_block_labels.pt'))
    end_tok = num_activities - 1
    _W = _acts.shape[1]
    _po_args = []
    _suf_lens = []
    for _i in range(len(_acts)):
        _end_pos = (_acts[_i] == end_tok).nonzero(as_tuple=True)[0]
        _pl = int(_end_pos[0]) if len(_end_pos) > 0 else _W
        _end_lbl_pos = (_act_lbl[_i] == end_tok).nonzero(as_tuple=True)[0]
        _al = int(_end_lbl_pos[0])
        _suf_lens.append(_al)
        _po_args.append((_acts[_i, :_pl].tolist(), [True] * _pl,
                         _act_lbl[_i, :_al].tolist(),
                         (_nb_labels[_i, :_al] > 0.5).tolist()))
    with ProcessPoolExecutor(max_workers=GES_WORKERS) as _pool:
        _ges_vals = list(_pool.map(ges_exact_compute_sample, _po_args))
    # bucket_order_similarity -> (order_sim, content_f1, combined) per sample
    _bo_order, _bo_content, _bo_comb = (
        list(_v) for _v in zip(*[bucket_order_similarity(*_a) for _a in _po_args]))
    ges = sum(_ges_vals) / len(_ges_vals) if _ges_vals else 1.0
    torch.save(torch.tensor(_ges_vals, dtype=torch.float32),
               os.path.join(results_path, 'ges_per_sample.pt'))
    torch.save({'bo_order_sim':  torch.tensor(_bo_order,   dtype=torch.float32),
                'bo_content_f1': torch.tensor(_bo_content, dtype=torch.float32),
                'bo_combined':   torch.tensor(_bo_comb,    dtype=torch.float32)},
               os.path.join(results_path, 'bo_per_sample.pt'))
    avg_results_dict.update({
        'ges_exact':     round(ges, 6),
        'bo_order_sim':  round(sum(_bo_order)   / len(_bo_order),   6),
        'bo_content_f1': round(sum(_bo_content) / len(_bo_content), 6),
        'bo_combined':   round(sum(_bo_comb)    / len(_bo_comb),    6),
    })
    path_name_average_results = os.path.join(results_path, 'averaged_results.pkl')

    
    # Retrieving and storing the dictionaries with the 
    # averaged results per prefix and suffix length
    results_dict_pref = inf_results[-2]
    results_dict_suf = inf_results[-1]

    _raw_test = torch.load(os.path.join('results_per_log', log_name, 'test_tensordataset.pt'))
    _pref_lens = (_raw_test[num_categoricals_pref - 1] != 0).sum(dim=1).tolist()
    # Appended per length: [..., ges_exact, bo_order, bo_content, bo_combined]
    _po_by_pref = {}
    _po_by_suf = {}
    for _plen, _slen, *_vals in zip(_pref_lens, _suf_lens, _ges_vals,
                                    _bo_order, _bo_content, _bo_comb):
        _po_by_pref.setdefault(int(_plen), []).append(_vals)
        _po_by_suf.setdefault(_slen, []).append(_vals)
    for _plen, _rows in _po_by_pref.items():
        if _plen in results_dict_pref:
            results_dict_pref[_plen].extend(sum(_c) / len(_c) for _c in zip(*_rows))
    for _slen, _rows in _po_by_suf.items():
        if _slen in results_dict_suf:
            results_dict_suf[_slen].extend(sum(_c) / len(_c) for _c in zip(*_rows))

    path_name_prefix = os.path.join(results_path, 'prefix_length_results_dict.pkl')
    path_name_suffix = os.path.join(results_path, 'suffix_length_results_dict.pkl')
    with open(path_name_prefix, 'wb') as file:
        pickle.dump(results_dict_pref, file)
    with open(path_name_suffix, 'wb') as file:
        pickle.dump(results_dict_suf, file)
    with open(path_name_average_results, 'wb') as file:
        pickle.dump(avg_results_dict, file)
    if do_train:
        for _f in os.listdir(backup_path):
            if _f.startswith('model_epoch_') and _f.endswith('.pt'):
                os.remove(os.path.join(backup_path, _f))

