"""This module contains the whole preprocessing loop. It takes the 
log as input, splits it, preprocesses it, creates prefix and suffix 
dataframes for both the train and test sets and then transforms 
these into tensors. 
"""

import os
import numpy as np
import pandas as pd
import torch
from Preprocessing.dataframes_pipeline import main_dataframe_pipeline
from Preprocessing.tensor_creation import generate_tensordata_train_test


def log_to_tensors(log, 
                   log_name, 
                   start_date, 
                   start_before_date, 
                   end_date, 
                   max_days, 
                   test_len_share, 
                   val_len_share, 
                   window_size, 
                   mode,
                   case_id = 'case:concept:name', 
                   act_label = 'concept:name', 
                   timestamp = 'time:timestamp',
                   cat_casefts = [], 
                   num_casefts = [], 
                   cat_eventfts = [], 
                   num_eventfts = [], 
                   outcome = None,
                   flip_prefix_test = False,
                   random_prefix_test = False):
    """Returns train or test data in batched datasets. 

    Parameters
    ----------
    log : pd.DataFrame 
        Event log to be preprocessed. 
    log_name : str
        Name of the event log to be processed. Will be contained 
        in file names written to disk throughout the entire preprocessing 
        procedure. 
    start_date : str or None
        "MM-YYYY" format. Only cases starting after or during the 
        specified month will be retained. If `None`, no cases will be 
        discarded based on `start_date`. 
    start_before_date : str or None
        "MM-YYYY" format. If not None, cases starting after that month 
        will be removed. 
    end_date : str or None 
        "MM-YYYY" format. Only cases ending before or during the 
        specified month will be retained. If `None`, no cases will be 
        discarded based on `end_date`. 
    max_days : _type_
        _description_
    test_len_share : float
        Fraction of last occurring cases assigned to the test set in 
        the chronological train-test split. In the SuTraN paper, this 
        was set to 0.25 for all event logs. 
    val_len_share : float 
        Percentage of cases in the training set that is assigned to the 
        validation set. The validation split is performed only after 
        having performed the train-test split, and the percentage hence 
        indicates the percentage of the training set cases after having 
        split the full event log in a training and test set. In the 
        SuTraN paper, this was set to 0.20 for all event logs. 
    
    window_size : int
        The max sequence length. Traces with case length (in number of 
        events) larger than `window_size` will be discarded. For the 
        SuTraN paper, `window_size` is set to percentile 98.5 of the 
        case length distribution, i.e. the 1.5% most extreme outliers 
        in terms of case length were discarded. 
    mode : {'preferred', 'workaround'}
        Manner in which the out-of-time train-test split is performed. 
        The 'preferred' split adheres the the approach adopted from 
        Weytjens et al, and hence, for cases containing 
        events both before and after the split point, the prefix-suffix 
        pairs for which the prefix contains at least one event after the 
        split point are assigned to the test set, while the other pairs 
        pertaining to these cases are discarded. 
        If `mode='workaround'`, prefix-suffix pairs derived from those 
        overlapping cases, and for which all prefix events occur before 
        the split point, are assigned to the training set, while other 
        pairs pertaining to these cases (i.e. pairs for which one or more 
        prefix events are recorded after the plit point) are discarded. 

        Consequently, for `mode='preferred'`, the training set will only 
        contain cases having ended before the split point, while for 
        `mode='workaround'`, the test set will only contain cases having 
        started after the split point. 
    case_id : str, optional
        Column name of column containing case IDs. By default 
        'case:concept:name'. 
    act_label : str, optional
        Column name of column containing activity labels. By default 
        'concept:name'. 
    timestamp : str, optional
        Column name of column containing timestamps. Column Should be of 
        the datetime64 dtype. By default 'time:timestamp'. 
    cat_casefts : list of str, optional
        List of column names of the categorical case features. By default 
        []. All categorical case features, if any, that should be 
        included in the final dataset tensors should be specified here. 
    num_casefts : list of str, optional
        List of column names of the numeric case features. By default 
        []. All numeric case features, if any, that should be 
        included in the final dataset tensors should be specified here. 
    cat_eventfts : list of str, optional
        List of column names of the categorical event features. By default 
        []. All categorical event features, if any, that should be 
        included in the final dataset tensors should be specified here. 
    num_eventfts : list of str, optional
        List of column names of the numeric event features. By default 
        []. All numeric event features, if any, that should be 
        included in the final dataset tensors should be specified here. 
    outcome : str, optional 
        String representing the name containing the binary outcome 
        column. By default `None`. The default should be retained if the 
        event log does not contain an outcome label, or if no tensor 
        containing the binary outcome labels for each prefix-suffx pair 
        (aka instance) should be generated. Note, if not `None`, the 
        respective outcome column should be a binary integer column 
        (i.e. contain either 0 or 1), and the binary value should be 
        constant for every event (i.e. dataframe row) pertaining 
        to the same case ID. 
    flip_prefix_test, random_prefix_test : bool
        Test-time perturbation (default False): reverse / randomly permute
        the events within each bucket of the test prefixes only, after the
        prefix/suffix split. Used by create_perturbed_test_data.py.
    """
    # Temporary fix, variable should be removed in all other functions as well 
    log_transformed = False
    print("Generating Dataframes...")
    train_pref_suff, val_pref_suff, test_pref_suff, cardinality_dict, num_cols_dict, cat_cols_dict, train_means_dict, train_std_dict = main_dataframe_pipeline(log,
                                                                                                                                                            log_name,
                                                                                                                                                            start_date,
                                                                                                                                                            start_before_date,
                                                                                                                                                            end_date,
                                                                                                                                                            max_days,
                                                                                                                                                            test_len_share,
                                                                                                                                                            val_len_share,
                                                                                                                                                            window_size,
                                                                                                                                                            log_transformed,
                                                                                                                                                            mode,
                                                                                                                                                            case_id,
                                                                                                                                                            act_label,
                                                                                                                                                            timestamp,
                                                                                                                                                            cat_casefts,
                                                                                                                                                            num_casefts,
                                                                                                                                                            cat_eventfts,
                                                                                                                                                            num_eventfts,
                                                                                                                                                            outcome,
                                                                                                                                                            flip_prefix_test=flip_prefix_test,
                                                                                                                                                            random_prefix_test=random_prefix_test)

    # New-block labels: 1.0 if suffix event starts a new block (timestamp differs
    # from the previous event), 0.0 if concurrent (same block) or padding.
    # Mirrors the computation in from_log_to_tensors_graph.py lines 198-203.
    output_dir = os.path.join('results_per_log', log_name)
    os.makedirs(output_dir, exist_ok=True)
    for split_name, ps in [('train', train_pref_suff), ('val', val_pref_suff), ('test', test_pref_suff)]:
        prefix_df  = ps[0]
        suffix_df  = ps[1]
        prefix_ids = list(prefix_df.drop_duplicates(subset=case_id)[case_id])
        pref_grp   = dict(list(prefix_df.groupby(case_id, sort=False)))
        suff_grp   = dict(list(suffix_df.groupby(case_id, sort=False)))
        all_nb = []
        for pid in prefix_ids:
            suff_ts = suff_grp[pid][timestamp].to_numpy()[1:]   # suffix_df starts with the last prefix event; drop it
            prev_ts = np.concatenate([[pref_grp[pid][timestamp].iloc[-1]], suff_ts[:-1]])
            nb_arr  = (suff_ts != prev_ts).astype(np.float32)
            nb_buf  = np.zeros(window_size, dtype=np.float32)
            nb_buf[:len(nb_arr)] = nb_arr
            all_nb.append(nb_buf)
        nb_tensor = torch.tensor(np.stack(all_nb), dtype=torch.float32)
        torch.save(nb_tensor, os.path.join(output_dir, f'{split_name}_new_block_labels.pt'))
    print(f"New-block labels saved to '{output_dir}/'.")

    n_train_cases = train_pref_suff[0]['orig_case_id'].nunique()
    n_val_cases   = val_pref_suff[0]['orig_case_id'].nunique()
    n_test_cases  = test_pref_suff[0]['orig_case_id'].nunique()
    print(f"Cases – train: {n_train_cases}  val: {n_val_cases}  test: {n_test_cases}")

    print("Generating Tensors...")
    train_data, val_data, test_data, num_pref_cat, num_suff_cat, pref_cat_cars, suff_cat_cars, num_activities = generate_tensordata_train_test(train_pref_suff,
                                                                                                                                     val_pref_suff,
                                                                                                                                     test_pref_suff,
                                                                                                                                     case_id, act_label,
                                                                                                                                     cardinality_dict,
                                                                                                                                     num_cols_dict,
                                                                                                                                     cat_cols_dict,
                                                                                                                                     window_size,
                                                                                                                                     outcome,
                                                                                                                                     log_name)

    # Prefix-suffix pairs actually retained (after out-of-time split debiasing).
    # Each tensor in the tuple has dim 0 = number of pairs.
    n_train_pairs = int(train_data[0].shape[0])
    n_val_pairs   = int(val_data[0].shape[0])
    n_test_pairs  = int(test_data[0].shape[0])
    print(f"Pairs – train: {n_train_pairs}  val: {n_val_pairs}  test: {n_test_pairs}")

    counts = {
        'n_train': n_train_cases, 'train_pairs': n_train_pairs,
        'n_val':   n_val_cases,   'val_pairs':   n_val_pairs,
        'n_test':  n_test_cases,  'test_pairs':  n_test_pairs,
    }
    return train_data, val_data, test_data, counts

    # These additional parameters are kind of redundant, since they can also be written from disk.
    # return train_data, val_data, test_data, num_pref_cat, num_suff_cat, pref_cat_cars, suff_cat_cars, num_activities, train_means_dict, train_std_dict
    
    
    
    
    