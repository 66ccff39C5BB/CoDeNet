import argparse
import gc
import os
import pickle
import jieba
import jieba.analyse
import numpy as np
import random
import torch
import time

from collections import defaultdict
from file_io import *
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix
from torch import nn, optim, functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import BertModel, BertTokenizer, RobertaTokenizer, RobertaModel, AdamW, get_linear_schedule_with_warmup

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


class PreparedDataset():
    def __init__(self, ids, texts, categories, tokenizer, max_len):
        self.ids = ids
        self.texts = texts
        
        self.fc_texts = []
        self.pc_texts = []
        Mask_Token = '[MASK]'
        for ori_text in self.texts:
            keywords = jieba.analyse.extract_tags(ori_text, topK=999999999, withWeight=True)
            ori_text = [word.strip() for word in ori_text.split(' ') if len(word.strip())>0]
            keywords_map = {}
            fc = []
            pc = []        
            for kws in keywords:
                keywords_map[kws[0]] = kws[1]
            for j in range(len(ori_text)):
                fc.append(Mask_Token)
                if ori_text[j] in keywords_map:
                    pc.append(Mask_Token)
                else:
                    pc.append(ori_text[j])
            self.fc_texts.append(' '.join(fc))
            self.pc_texts.append(' '.join(pc))
        assert len(self.texts) == len(self.fc_texts)
        assert len(self.fc_texts) == len(self.pc_texts)

        self.categories = categories
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, item):
        # add counterfactual_text code
        results = []
        ids = self.ids[item]
        texts = [str(self.texts[item]), str(self.fc_texts[item]), str(self.pc_texts[item])]

        for text in texts:
            category = self.categories[item]
            encoding = self.tokenizer.encode_plus(
                text,
                add_special_tokens=True,
                max_length=self.max_len,
                return_token_type_ids=False,
                #pad_to_max_length=True,
                padding = "max_length",
                return_attention_mask=True,
                truncation=True,
                return_tensors='pt',
                )

            results.append({
                    'text': text,
                    'input_ids': encoding['input_ids'].flatten(),
                    'attention_mask': encoding['attention_mask'].flatten(),
                    'categories': torch.tensor(category, dtype=torch.float)
                })
        return {
            'id': ids,
            'text': [result['text'] for result in results],
            'input_ids': [result['input_ids'] for result in results],
            'attention_mask': [result['attention_mask'] for result in results],
            'categories': results[0]['categories']
        }


class CategoryClassifier(nn.Module):
    def __init__(self, n_labels, pretrained_model = 'bert-base-cased', hidden_sizes = [256, 128]):
        super(CategoryClassifier, self).__init__()
        if 'roberta' in pretrained_model:
            self.bert = RobertaModel.from_pretrained(pretrained_model)
        else:
            self.bert = BertModel.from_pretrained(pretrained_model)
        self.drop = nn.Dropout(p=0.1)
        if hidden_sizes is None:
            self.hidden_sizes = []
            self.out = nn.Linear(self.bert.config.hidden_size, n_labels)
        else:
            self.hidden_sizes = hidden_sizes
            self.hidden_layers = []
            self.hidden_layers.append(nn.Linear(self.bert.config.hidden_size, hidden_sizes[0]))
            self.hidden_layers.append(nn.ReLU())
            for i in range(1, len(hidden_sizes)):
                self.hidden_layers.append(nn.Linear(hidden_sizes[i-1], hidden_sizes[i]))
                self.hidden_layers.append(nn.ReLU())
            self.hidden_layers = nn.Sequential(*self.hidden_layers)
            self.out = nn.Linear(hidden_sizes[-1], n_labels)
        self.sigmoid = nn.Sigmoid()

    def forward(self, input_ids, attention_mask, return_dict=False):
        _, pooled_output = self.bert(input_ids=input_ids, attention_mask=attention_mask, return_dict=return_dict)
        output = self.drop(pooled_output)
        if len(self.hidden_sizes) != 0:
            output = self.hidden_layers(output)
        output = self.out(output)
        output = self.sigmoid(output)
        return output


def create_data_loader(dataset, tokenizer, label_names, max_len, batch_size):

    ids, texts, categories = [], [], []
 
    for item in dataset:
        item_classifier = str(item['label_id'])
        while len(item_classifier) < len(label_names): item_classifier = '0' + item_classifier
        label = [int(x) for x in item_classifier]
        assert len(label) == len(label_names)
        categories.append(label)
        texts.append(item['text'])
        ids.append(item['id'])
    

    ds = PreparedDataset(ids=np.array(ids),
                         texts=np.array(texts),
                         categories=np.array(categories),
                         tokenizer=tokenizer,
                         max_len=max_len)
    return DataLoader(ds, batch_size=batch_size, num_workers=4)


class WeightedCrossEntropy(nn.Module):
    def __init__(self, label_freq):
        """
        label_freq: dict 或 list, 每个标签的正样本数
        """
        super(WeightedCrossEntropy, self).__init__()
        self.label_freq = np.array(label_freq)
        # Inverse Propensity
        self.label_weight = 1.0 / (self.label_freq + 1e-8)  
        self.label_weight = torch.tensor(self.label_weight, dtype=torch.float).to(device)
        self.softmax = nn.Softmax(dim=1)
    
    def forward(self, inputs, targets):
        """
        inputs: (batch, num_labels)
        targets: (batch, num_labels)
        """
        inputs = self.softmax(inputs)
        loss = - targets * torch.log(inputs + 1e-8) - (1 - targets) * torch.log(1 - inputs + 1e-8)
        weighted_loss = loss * self.label_weight
        return weighted_loss.sum(dim=1).mean()


def train_epoch(model, data_loader, loss_fn, optimizer, scheduler, cur_threshold=[0.5]):
    model = model.train()
    losses = []
    pred_list, true_list = [], []
    cur_threshold = torch.tensor(cur_threshold).to(device)

    for d in data_loader:
        input_ids = d["input_ids"][0].to(device)
        attention_mask = d["attention_mask"][0].to(device)
        categories = d["categories"].to(device)

        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        loss = loss_fn(outputs, categories)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()

        losses.append(loss.item())
        preds = (outputs > cur_threshold).to(torch.float)
        pred_list.extend(preds.tolist())
        true_list.extend(categories.tolist())

    f1_mi = f1_score(y_true=true_list, y_pred=pred_list, average='micro')
    f1_mac = f1_score(y_true=true_list, y_pred=pred_list, average='macro')

    return {'f1_micro': f1_mi, 'f1_macro': f1_mac}, np.mean(losses)


def eval_model(model, data_loader, device):
    model = model.eval()

    outputs = []
    true_classes = []
    with torch.no_grad():
        for d in data_loader:
            input_ids = d["input_ids"][0].to(device)
            attention_mask = d["attention_mask"][0].to(device)
            categories = d["categories"].to(device)            
            outputs.append(model(input_ids=input_ids, attention_mask=attention_mask))
            true_classes.append(categories)


    best_threshold = [0.5 for _ in label_list]
    best_threshold = torch.tensor(best_threshold).to(device)

    pred_list = []
    true_list = []
    for o, categories in zip(outputs, true_classes):
        preds = (o > best_threshold).to(torch.float)
        pred_list.append(preds.tolist())
        true_list.append(categories.tolist())
    pred_list = sum(pred_list, [])
    true_list = sum(true_list, [])
    f1_mi = f1_score(y_true=true_list, y_pred=pred_list, average='micro')
    f1_mac = f1_score(y_true=true_list, y_pred=pred_list, average='macro')

    
    result = {}
    result['f1_micro'] = f1_mi
    result['f1_macro'] = f1_mac
    return result


def get_predictions(model, data_loader, best_threshold):
    model = model.eval()
    sentences = []
    predictions = []
    prediction_probs = []
    real_values = []
    best_threshold = torch.tensor(best_threshold).to(device)

    with torch.no_grad():
        for d in data_loader:
            texts = d["text"][0]
            input_ids = d["input_ids"][0].to(device)
            attention_mask = d["attention_mask"][0].to(device)
            categories = d["categories"].to(device)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            preds = (outputs > best_threshold).to(torch.float)
            sentences.extend(texts)
            predictions.extend(preds)
            prediction_probs.extend(outputs)
            real_values.extend(categories)

    predictions = torch.stack(predictions).cpu()
    prediction_probs = torch.stack(prediction_probs).cpu()
    real_values = torch.stack(real_values).cpu()
    return sentences, predictions, prediction_probs, real_values


def train_model(train_set, val_set, pretrained_model = 'bert-base-cased', hidden_sizes = [256, 128],
                saved_model_file = 'best_model_state.bin', saved_history_file = 'history_file.json', saved_best_threshold = 'best_threshold.json',
                epochs = 40, max_len = 256, batch_size = 8, warm_up_path = None):

    # prepare dataset
    if 'roberta' in pretrained_model:
        vocab_file = os.path.join(pretrained_model, 'vocab.json')
        merges_file = os.path.join(pretrained_model, 'merges.txt')
        tokenizer = RobertaTokenizer(vocab_file, merges_file)
    else:
        tokenizer = BertTokenizer.from_pretrained(pretrained_model)

    train_data_loader = create_data_loader(train_set, tokenizer, label_list, max_len, batch_size)
    val_data_loader = create_data_loader(val_set, tokenizer, label_list, max_len, batch_size)

    model = CategoryClassifier(len(label_list), pretrained_model, hidden_sizes)
    # load warm up model
    load_path = warm_up_path
    model.load_state_dict(torch.load(load_path))
    model = model.to(device)
    print('Model hidden sizes: ', model.hidden_sizes) 

    optimizer = AdamW(model.parameters(), lr=2e-5, correct_bias=True)
    total_steps = len(train_data_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=0,
        num_training_steps=total_steps
        )
    
    # 统计标签频次
    label_freq = [0] * len(label_list)
    for item in train_set:
        label = [int(x) for x in str(item['label_id']).zfill(len(label_list))]
        for i, l in enumerate(label):
            if l == 1:
                label_freq[i] += 1

    loss_fn = WeightedCrossEntropy(label_freq).to(device)

    history = defaultdict(list)
    best_metric = 0
    best_epoch = -1
    write_single_dict_to_json_file(saved_history_file, {}, "w")
    cur_threshold = [0.5 for _ in label_list]
    
    for epoch in range(epochs):
        print('-' * 50)
        print(f'Epoch {epoch + 1}/{epochs}')
        
        train_val_results, mean_loss = train_epoch(model, train_data_loader, loss_fn, optimizer, scheduler, cur_threshold = cur_threshold)
        train_f1_macro = train_val_results['f1_macro']
        print(f'Train f1 macro: {train_f1_macro}')
        
        val_result = eval_model(model, val_data_loader, device)

        f1_macro = val_result['f1_macro']
        f1_micro = val_result['f1_micro']
      
        if f1_macro + f1_micro > best_metric:
            torch.save(model.state_dict(), saved_model_file)
            json.dump(cur_threshold, open(saved_best_threshold, 'w+'))
            print('Model saved.')
            best_metric = f1_macro + f1_micro
            best_epoch = epoch + 1

        # save history step
        print('val_f1_macro: ', f1_macro)
        print('train_f1_mac: ', train_f1_macro)

        history_dict = {}
        history_dict['epoch'] = str(epoch + 1)
        history_dict['best_epoch'] = str(best_epoch)
        history_dict['best_metric'] = str(best_metric)
        history_dict['train_result'] = train_val_results
        history_dict['val_result'] = val_result
        write_single_dict_to_json_file(saved_history_file, history_dict)
        
        torch.cuda.empty_cache()
        gc.collect()
        print('-' * 50)

    
 
def test_dataset(test_set, pretrained_model = 'bert-base-cased', hidden_sizes = [256, 128],
                saved_model_file = 'best_bert_model.bin', saved_best_threshold = 'best_threshold.json',
                saved_history_file = 'best_bert_model.json', max_len = 256, batch_size = 8):
    
    if 'roberta' in pretrained_model:
        vocab_file = os.path.join(pretrained_model, 'vocab.json')
        merges_file = os.path.join(pretrained_model, 'merges.txt')
        tokenizer = RobertaTokenizer(vocab_file, merges_file)
    else:
        tokenizer = BertTokenizer.from_pretrained(pretrained_model)
    best_threshold = json.load(open(saved_best_threshold, 'r'))

    test_data_loader = create_data_loader(test_set, tokenizer, label_list, max_len, batch_size)

    loss_fn = nn.CrossEntropyLoss().to(device)

    model = CategoryClassifier(len(label_list), pretrained_model, hidden_sizes)
    model.load_state_dict(torch.load(saved_model_file))
    model = model.to(device)
    
    texts, pred_list, pred_probs, true_list = get_predictions(model, test_data_loader, best_threshold)
   
    pred_list = pred_list.tolist()
    true_list = true_list.tolist()
    
    f1_mi = f1_score(y_true=true_list, y_pred=pred_list, average='micro')
    re_mi = recall_score(y_true=true_list, y_pred=pred_list, average='micro')
    pre_mi = precision_score(y_true=true_list, y_pred=pred_list, average='micro')
    
    f1_mac = f1_score(y_true=true_list, y_pred=pred_list, average='macro')
    re_mac = recall_score(y_true=true_list, y_pred=pred_list, average='macro')
    pre_mac = precision_score(y_true=true_list, y_pred=pred_list, average='macro')
    
    result = {}
    result['f1_micro'] = f1_mi
    result['recall_micro'] = re_mi
    result['precision_micro'] = pre_mi
    
    result['f1_macro'] = f1_mac
    result['recall_macro'] = re_mac
    result['precision_macro'] = pre_mac
    
    print('Result: ', result)
    return result

def main(args):

    train_path = "Dataset/train_"+args.dataset+".json"
    val_path = "Dataset/val_"+args.dataset+".json"
    test_path = "Dataset/test_"+args.dataset+".json"
        
    train_set = read_list_from_jsonl_file(train_path)
    val_set = read_list_from_jsonl_file(val_path)
    test_set = read_list_from_jsonl_file(test_path)

    if (args.mode == 'train'):
        if not os.path.exists(args.resume_path):
            os.makedirs(args.resume_path)
    
        train_model(train_set, val_set, pretrained_model = args.model_name, hidden_sizes = args.hidden_size,
                    saved_model_file = args.resume_path + '/best_bert_model.bin',
                    saved_history_file = args.resume_path + '/best_bert_model.json',
                    saved_best_threshold = args.resume_path + '/best_threshold.json', epochs = args.epochs,
                    warm_up_path = args.warm_up_path)
    
    test_dataset(test_set, pretrained_model = args.model_name, hidden_sizes = args.hidden_size,\
                 saved_model_file = args.resume_path + '/best_bert_model.bin',
                 saved_history_file = args.resume_path + '/best_bert_model.json',
                 saved_best_threshold = args.resume_path + '/best_threshold.json',
                 max_len = args.max_length, batch_size = args.test_batch_size)

if __name__ == "__main__":

    #fix random seed
    seed = 42
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    
    current_time = time.strftime("%Y%m%d%H%M%S")

    parser = argparse.ArgumentParser(description='Training Parameters')
    parser.add_argument('--mode', type=str, default='train')
    parser.add_argument('--model_name', type=str, default='bert-base-cased')
    parser.add_argument('--dataset', type=str, default='depressionEMO')
    parser.add_argument('--epochs', type=int, default=40)
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--test_batch_size', type=int, default=16)
    parser.add_argument('--max_length', type=int, default=256)
    
    parser.add_argument('--hidden_size', action='append', type=int)
    parser.add_argument('--warm_up_path', type=str, default='bert-base/20241217192038/best_bert_model.bin')

    parser.add_argument('--resume_path', type=str, default='bert-base/'+current_time)
    args = parser.parse_args()

    print(args)
    with open("Dataset/"+args.dataset+"_labels.pkl", "rb") as f:
        label_list = pickle.load(f)
    main(args)
    