hidden_size=64
time=$(date "+%Y%m%d-%H%M%S")
CUDA_VISIBLE_DEVICES=2 python warmup.py --mode "train" --model_name "yourpath/bert-base-uncased" --epochs 25\
    --batch_size 8 --max_length 256 --train_path "Dataset/train.json" --val_path "Dataset/val.json" --test_path "Dataset/test.json"\
    --hidden_size $hidden_size --resume_path "bert-base/${time}_hiddensize${hidden_size}"

GCE_q=0.1
CUDA_VISIBLE_DEVICES=2 python co_train_and_test.py --warm_up_path "bert-base/${time}_hiddensize${hidden_size}/best_bert_model.bin" --GCE_q $GCE_q \
    --mode "train" --model_name "yourpath/bert-base-uncased" --epochs 50\
    --batch_size 8 --max_length 256 --train_path "Dataset/train.json" --val_path "Dataset/val.json" --test_path "Dataset/test.json"\
    --hidden_size $hidden_size --resume_path "bert-base/${time}_hiddensize${hidden_size}/GCE_q${GCE_q}" 