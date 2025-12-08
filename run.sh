hidden_size=64
datasetname="depressionEMO"
time=$(date "+%Y%m%d-%H%M%S")
CUDA_VISIBLE_DEVICES=2 python warmup.py --mode "train" --model_name "yourBaseModelPath/bert-base-uncased" --epochs 50\
    --batch_size 16 --max_length 256 --dataset $datasetname\
    --hidden_size $hidden_size --resume_path "bert-base-${datasetname}/${time}_hiddensize${hidden_size}"

GCE_q=0.1
CUDA_VISIBLE_DEVICES=2 python co_train_and_test.py --warm_up_path "bert-base-${datasetname}/${time}_hiddensize${hidden_size}/best_bert_model.bin" --GCE_q $GCE_q \
    --mode "train" --model_name "yourBaseModelPath/bert-base-uncased" --epochs 100\
    --batch_size 16 --max_length 256 --dataset $datasetname\
    --hidden_size $hidden_size --resume_path "bert-base-${datasetname}/${time}_hiddensize${hidden_size}/GCE_q${GCE_q}"