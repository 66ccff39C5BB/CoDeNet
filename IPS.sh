hidden_size=64
datasetname="depressionEMO"
time=$(date "+%Y%m%d-%H%M%S")
CUDA_VISIBLE_DEVICES=2 python warmup.py --mode "train" --model_name "yourBaseModelPath/bert-base-uncased" --epochs 50\
    --batch_size 16 --max_length 256 --dataset $datasetname\
    --hidden_size $hidden_size --resume_path "bert-base-${datasetname}/${time}_hiddensize${hidden_size}"

CUDA_VISIBLE_DEVICES=2 python IPS.py --warm_up_path "bert-base-${datasetname}/${time}_hiddensize${hidden_size}/best_bert_model.bin" \
    --mode "train" --model_name "yourBaseModelPath/bert-base-uncased" --epochs 100\
    --batch_size 16 --max_length 256 --dataset $datasetname\
    --hidden_size $hidden_size --resume_path "bert-base-IPS-${datasetname}/${time}_hiddensize${hidden_size}" 
