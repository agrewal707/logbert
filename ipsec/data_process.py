#!/usr/bin/env python3

import sys
sys.path.append("../")

import os
import gc
import re
import pandas as pd
import numpy as np
from logparser import Spell, Drain
import argparse
from tqdm import tqdm
from logdeep.dataset.session import sliding_window

tqdm.pandas()
pd.options.mode.chained_assignment = None

def write_sequences(filename, df):
    with open(filename, "w") as f:
        for _, row in df.iterrows():
            for val in row['EventId']:
                f.write(val + " ")
            f.write("\n")

    with open(filename+"_meta", "w") as f:
        f.write("SeqId|Content|EventTemplate\n")
        for seq_id, row in df.iterrows():
            f.write(str(seq_id)+"|")
            for event_id in row['EventId']:
                f.write(event_id + " ")
            f.write("\n")
            for content,event_tmpl in zip(row['Content'],row['EventTemplate']):
                f.write(str(seq_id)+"|"+content+"|"+event_tmpl+"\n")
            f.write("\n")

def parse_log(input_dir, output_dir, log_file, parser_type):
    log_format = '<Label> <Month> <Day> <Time> <Hostname> <process>: <Subsys> <Content>'  # ipsec log format
    regex = [
        r"(0x)[0-9a-fA-F]+",  # hexadecimal
        r'\d+\.\d+\.\d+\.\d+',  # IP
        r'(?<=[^A-Za-z0-9_])(\-?\+?\d+)(?=[^A-Za-z0-9])|[0-9]+$',  # Numbers
        r'(?<=add connection )(\'.+?\')',
        r'(?<=interface )([a-z0-9]+)',
        r'(?<=vici initiate )(\'.+?\')',
        r'(?<=initiating IKE_SA )([A-Za-z0-9_]+)',
        r'(?<=IKE_SA )([A-Za-z0-9_]+)',
        r'(?<=establishing CHILD_SA )([A-Za-z0-9_]+)',
        r'(?<=CHILD_SA )([A-Za-z0-9_]+)',
        r'(?<=inbound CHILD_SA )([A-Za-z0-9_]+)',
        r'(?<=outbound CHILD_SA )([A-Za-z0-9_]+)',
    ]
    keep_para = False
    if parser_type == "drain":
        # the hyper parameter is set according to http://jmzhu.logpai.com/pub/pjhe_icws2017.pdf
        st = 0.5  # Similarity threshold
        depth = 5  # Depth of all leaf nodes
        parser = Drain.LogParser(
            log_format,
            indir=input_dir,
            outdir=output_dir,
            depth=depth,
            st=st,
            rex=regex,
            keep_para=keep_para,
        )
        parser.parse(log_file)
    elif parser_type == "spell":
        tau = 0.55
        parser = Spell.LogParser(
            indir=data_dir,
            outdir=output_dir,
            log_format=log_format,
            tau=tau,
            rex=regex,
            keep_para=keep_para,
        )
        parser.parse(log_file)


def preprocess_logs(in_file, out_file):
    lines = []
    with open(in_file) as f:
        for line in f:
            line = line.rstrip()
            if re.search('Starting|initiate|initiating|generating|sending|received|parsed|establishing|established|deleting|deleted|rekey|retransmits|interface|closed', line):
                lines.append(line+"\n")

    with open(out_file, "w") as f:
        f.writelines(lines)

#
# def merge_list(time, activity):
#     time_activity = []
#     for i in range(len(activity)):
#         temp = []
#         assert len(time[i]) == len(activity[i])
#         for j in range(len(activity[i])):
#             temp.append(tuple([time[i][j], activity[i][j]]))
#         time_activity.append(np.array(temp))
#     return time_activity


def line_sliding_window(raw_data, para):
    """
    split logs into sliding windows/session
    :param raw_data: dataframe columns=[timestamp, label, eventid, time duration]
    :param para:{window_size: lines, step_size: lines}
    :return: dataframe columns=[eventids, time durations, label]
    """
    log_size = raw_data.shape[0]
    label_data, time_data = raw_data.iloc[:, 1], raw_data.iloc[:, 0]
    logkey_data, deltaT_data = raw_data.iloc[:, 2], raw_data.iloc[:, 3]
    content_data = raw_data.iloc[:, 4]
    template_data = raw_data.iloc[:, 5]

    new_data = []
    start_end_index_pair = []

    start_index = 0
    end_index = min(para["window_size"], log_size)

    start_end_index_pair.append(tuple([start_index, end_index]))

    # move the start and end index until next sliding window
    num_session = 1
    while end_index < log_size:
        start_index = start_index + para["step_size"]
        end_index = start_index + para["window_size"]

        # when start_index == end_index, there are no lines in the window
        if start_index != end_index:
            start_end_index_pair.append(tuple([start_index, end_index]))

        num_session += 1
        if num_session % 1000 == 0:
            print("process {} line window".format(num_session), end="\r")

    for start_index, end_index in start_end_index_pair:
        dt = deltaT_data[start_index:end_index].values
        dt[0] = 0
        new_data.append(
            [
                time_data[start_index:end_index].values,
                max(label_data[start_index:end_index]),
                logkey_data[start_index:end_index].values,
                dt,
                content_data[start_index:end_index].values,
                template_data[start_index:end_index].values
            ]
        )

    assert len(start_end_index_pair) == len(new_data)
    print(
        "there are %d instances (sliding windows) in this dataset\n"
        % len(start_end_index_pair)
    )
    return pd.DataFrame(new_data, columns=raw_data.columns)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(required=True)
    parser.add_argument('-w', "--window-size", default='10', type=int, help='window size(seconds)')
    parser.add_argument('-s', "--step-size", default='5', type=int, help='step size(seconds)')

    train_parser = subparsers.add_parser("train")
    train_parser.set_defaults(mode="train")
    train_parser.add_argument("-f", "--file", type=str, required=True)
    train_parser.add_argument('-tr', "--train-ratio", default=0.9, type=float, help="train ratio")

    predict_parser = subparsers.add_parser("test")
    predict_parser.set_defaults(mode="test")
    predict_parser.add_argument("-f", "--file", type=str, required=True)

    show_parser = subparsers.add_parser("show")
    show_parser.set_defaults(mode="show")
    show_parser.add_argument("-f", "--file", type=str, required=True)

    args = parser.parse_args()
    print(args)

    input_dir = os.path.dirname(args.file) + "/"
    args.file = os.path.basename(args.file)
    output_dir = './output/'+args.file+'/'
    os.makedirs(output_dir, exist_ok=True)

    input_file = input_dir + args.file
    preprocessed_file = args.file + "_1"
    templates_file = output_dir + preprocessed_file + "_templates.csv"
    structured_file = output_dir + preprocessed_file + "_structured.csv"

    # preprocess logs to remove uninteresting logs
    preprocess_logs(input_file, input_dir + preprocessed_file)

    # parse logs into templates using DRAIN
    parse_log(input_dir, output_dir, preprocessed_file, 'drain')

    # generate sequences using sliding window
    df = pd.read_csv(structured_file)

    # data preprocess
    df["datetime"] = pd.to_datetime(df["Time"], format="%H:%M:%S")
    df["timestamp"] = df["datetime"].values.astype(np.int64) // 10 ** 9
    df["deltaT"] = df["datetime"].diff() / np.timedelta64(1, "s")
    df["deltaT"].fillna(0)
    # convert time to UTC timestamp
    # df['deltaT'] = df['datetime'].apply(lambda t: (t - pd.Timestamp("1970-01-01")) // pd.Timedelta('1s'))

    # sampling with sliding window
    sequences_df = line_sliding_window(
        df[["timestamp", "Label", "EventId", "deltaT", "Content", "EventTemplate"]],
        para={"window_size": int(args.window_size), "step_size": int(args.step_size)},
    )

    if args.mode == 'train':
        # Training sequences
        sequences_df = sequences_df[sequences_df["Label"] == 0]
        #sequences_df = sequences_df.sample(frac=1, random_state=12).reset_index(
        #    drop=True
        #)  # shuffle
        normal_len = len(sequences_df)
        train_len = int(normal_len * args.train_ratio)

        train = sequences_df[:train_len]
        write_sequences(os.path.join(output_dir, "train"), train)

        print("training size {}".format(train_len))

        # Normal Test sequences
        test = sequences_df[train_len:]
        write_sequences(os.path.join(output_dir, "test"), test)
        print("test normal size {}".format(normal_len - train_len))

        del sequences_df
        del train
        del test
        gc.collect()

    if args.mode == 'test':
        # Abnormal Test sequences
        sequences_df = sequences_df[sequences_df["Label"] == 1]
        write_sequences(os.path.join(output_dir, "test"), sequences_df)
        print("test abnormal size {}".format(len(sequences_df)))

    if args.mode == 'show':
        # Abnormal Test sequences
        write_sequences(os.path.join(output_dir, "show"), sequences_df)
        print("test abnormal size {}".format(len(sequences_df)))