```shell script
[~/projects/logbert/ipsec]

TRAINING:

# preprocess log file to be used for training
$ ./data_process.py -w 20 -s 1 train -f dataset/ipsec.log

# generate model vocabulary from training data
$ ./logbert.py vocab -f dataset/ipsec.log

# train the model
$ ./logbert.py train -f datatset/ipsec.log

TESTING:

# preprocess log file to be used for testing.
# NOTE: The first field must be the label field with values 0 and 1
# for normal and abnormal logs respectively. These labels are used to isolate
# abnormal portions of the log for calculation of performance metrics.
$ ./data_process.py -w 20 -s 10 test -f dataset/ipsec_no_proposal_chosen.log

# perform prediction on test log file (specified with -t option)
# using model previously trained with training file (specified with -f option).
# This also calculates precision/recall/F1-score based on normal and abnormal sequences.
$ ./logbert.py test -f datatset/ipsec.log -t dataset/ipsec_no_proposal_chosen.log

GENERAL USE (ONCE MODEL IS TRAINED AND TESTED):
# preprocess log file to be used for showing abnormal sequences
$ ./data_process.py -w 20 -s 10 show -f dataset/ipsec_no_proposal_chosen.log

# perform prediction on given log file (specified with -t option)
# using model previously trained with training file (specified with -f option).
# the threshold ratio of (undetected tokens) / (masked tokens) must be specified with -s
# option. This ratio output by test command above.
$ ./logbert.py show -f datatset/ipsec.log -t dataset/ipsec_no_proposal_chosen.log -s 0.1

```

