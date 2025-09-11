#!/usr/bin/env python3

import sys
sys.path.append("../")

import argparse
from sklearn.preprocessing import StandardScaler, MinMaxScaler

from bert_pytorch.dataset import WordVocab
from bert_pytorch import Predictor, Trainer
from logdeep.tools.utils import *

options = dict()
options["device"] = "cuda" if torch.cuda.is_available() else "cpu"

options["window_size"] = 32
options["adaptive_window"] = True
options["seq_len"] = 32
options["max_len"] = 32  # for position embedding
options["min_len"] = 4

options["mask_ratio"] = 0.65

options["train_ratio"] = 1
options["valid_ratio"] = 0.1
options["test_ratio"] = 1

# features
options["is_logkey"] = True
options["is_time"] = False

options["hypersphere_loss"] = False
options["hypersphere_loss_test"] = False

options["scale"] = None  # MinMaxScaler()

# model
options["hidden"] = 256  # embedding size
options["layers"] = 4
options["attn_heads"] = 4

options["epochs"] = 200
options["n_epochs_stop"] = 10
options["batch_size"] = 2

options["corpus_lines"] = None
options["on_memory"] = True
options["num_workers"] = 5
options["lr"] = 1e-3
options["adam_beta1"] = 0.9
options["adam_beta2"] = 0.999
options["adam_weight_decay"] = 0.00
options["with_cuda"] = True
options["cuda_devices"] = None
options["log_freq"] = None

# predict
options["num_candidates"] = 4
options["gaussian_mean"] = 0
options["gaussian_std"] = 1

seed_everything(seed=1234)
print("device", options["device"])
print("features logkey:{} time: {}".format(options["is_logkey"], options["is_time"]))
print("mask ratio", options["mask_ratio"])

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(required=True)

    train_parser = subparsers.add_parser("train")
    train_parser.set_defaults(mode="train")
    train_parser.add_argument("-f", "--file", type=str, required=True)

    predict_parser = subparsers.add_parser("test")
    predict_parser.set_defaults(mode="test")
    predict_parser.add_argument("-f", "--train-file", type=str, required=True)
    predict_parser.add_argument("-t", "--test-file", type=str, required=True)

    predict_parser = subparsers.add_parser("show")
    predict_parser.set_defaults(mode="show")
    predict_parser.add_argument("-f", "--train-file", type=str, required=True)
    predict_parser.add_argument("-t", "--test-file", type=str, required=True)
    predict_parser.add_argument("-s", "--seq-threshold", type=float, required=True)

    vocab_parser = subparsers.add_parser("vocab")
    vocab_parser.set_defaults(mode="vocab")
    vocab_parser.add_argument("-f", "--file", type=str, required=True)

    args = parser.parse_args()
    print("arguments", args)

    if args.mode == "train":
        args.file = os.path.basename(args.file)
        options["output_dir"] = './output/' + args.file + '/'
        options["model_dir"] = options["output_dir"] + "bert/"
        os.makedirs(options["model_dir"] , exist_ok=True)
        options["model_path"] = options["model_dir"] + "best_bert.pth"
        options["train_path"] = options["output_dir"] + "train"
        options["train_vocab"] = options["output_dir"] + "train"
        options["vocab_path"] = options["output_dir"] + "vocab.pkl"
        options["scale_path"] = options["model_dir"] + "scale.pkl"
        Trainer(options).train()

    elif args.mode == "test":
        args.train_file = os.path.basename(args.train_file)
        options["normal_dir"] = './output/' + args.train_file + '/'
        options["model_dir"] = options["normal_dir"] + 'bert/'
        options["model_path"] = options["model_dir"] + "best_bert.pth"
        options["vocab_path"] = options["normal_dir"] + "vocab.pkl"
        options["test_normal_path"] = options["normal_dir"] + "test"
        options["scale_path"] = options["model_dir"] + "scale.pkl"

        args.test_file = os.path.basename(args.test_file)
        options["output_dir"] = './output/' + args.test_file + '/'
        options["test_anomaly_path"] = options["output_dir"] + "test"
        Predictor(options).predict()

    elif args.mode == "show":
        args.train_file = os.path.basename(args.train_file)
        options["normal_dir"] = './output/' + args.train_file + '/'
        options["model_dir"] = options["normal_dir"] + 'bert/'
        options["model_path"] = options["model_dir"] + "best_bert.pth"
        options["vocab_path"] = options["normal_dir"] + "vocab.pkl"
        options["scale_path"] = options["model_dir"] + "scale.pkl"

        args.test_file = os.path.basename(args.test_file)
        options["output_dir"] = './output/' + args.test_file + '/'
        options["test_anomaly_path"] = options["output_dir"] + "show"
        Predictor(options).show(args.seq_threshold)

    elif args.mode == "vocab":
        args.file = os.path.basename(args.file)
        options["output_dir"] = './output/' + args.file + '/'
        options["vocab_path"] = options["output_dir"] + "vocab.pkl"
        options["train_vocab"] = options["output_dir"] + "train"
        with open(options["train_vocab"], "r") as f:
            logs = f.readlines()
        vocab = WordVocab(logs)
        print("vocab_size", len(vocab))
        vocab.save_vocab(options["vocab_path"])
