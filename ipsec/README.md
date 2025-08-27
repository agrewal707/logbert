```shell script
[~/projects/logbert/ipsec]

# preprocess log file to be used for training
$ ./data_process.py train -f dataset/ipsec.log

# preprocess log file to be used for prediction/inference 
$ ./data_process.py predict -f dataset/ipsec_no_proposal_chosen.log

# generate model vocabulary from training data
$ ./logbert.py vocab -f dataset/ipsec.log

# train the model
$ ./logbert.py train -f datatset/ipsec.log

# perform prediction on test log file (specified with -t option) 
# using model previously trained with training file (specified with -f option).
$ ./logbert.py predict -f datatset/ipsec.log -t dataset/ipsec_no_proposal_chosen.log
```

