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

class BiasCategoryClassifier(nn.Module):
    def __init__(self, n_labels, pretrained_model = 'bert-base-cased', hidden_sizes = [256, 128]):
        super(BiasCategoryClassifier, self).__init__()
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


class GeneralizedCrossEntropy(nn.Module):
    def __init__(self, q=0.5):
        super(GeneralizedCrossEntropy, self).__init__()
        self.q = q
        self.softmax = nn.Softmax(dim=1)

    def forward(self, inputs, targets):
        inputs = self.softmax(inputs)
        loss = (1 - torch.pow(inputs, self.q)) * targets / self.q
        loss = loss.sum(dim=1).mean()
        return loss

class WeightedCrossEntropy(nn.Module):
    def __init__(self):
        super(WeightedCrossEntropy, self).__init__()
        self.softmax = nn.Softmax(dim=1)

    def cross_entropy(self, inputs, targets):
        # without sum
        return -targets * torch.log(inputs)

    def forward(self, ids, bias_inputs, inputs, targets):
        inputs = self.softmax(inputs)
        bias_loss = self.cross_entropy(bias_inputs, targets)
        debias_loss = self.cross_entropy(inputs, targets)
        weight = 1 - bias_loss / (bias_loss + debias_loss + 1e-8)
        
        global sample_weights
        for i in range(len(ids)):
            for j in range(len(label_list)):
                sample_weights[ids[i]][j] = weight[i][j].item()

        loss = weight.detach() * debias_loss
        return loss.sum(dim=1).mean()


def train_epoch(bias_model, model, data_loader, bias_loss_fn, loss_fn, bias_optimizer, optimizer, device, bias_scheduler, scheduler, cur_threshold, cur_x = 0, cur_y = 0):

    bias_model = bias_model.train()
    model = model.train()
    bias_losses = []
    losses = []
    bias_pred_list = []
    bias_true_list = []
    pred_list = []
    true_list = []
    cur_threshold = torch.tensor(cur_threshold).to(device)
    
    for d in data_loader:
        
        ids = d["id"]

        input_ids = d["input_ids"][0].to(device)
        attention_mask = d["attention_mask"][0].to(device)
        categories = d["categories"].to(device)

        bias_outputs = bias_model(input_ids=input_ids, attention_mask=attention_mask)
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)


        bias_loss = bias_loss_fn(bias_outputs, categories)
        loss = loss_fn(ids, bias_outputs, outputs, categories)

        # calculate the counterfactual text
        with torch.no_grad():
            input_ids_fc = d["input_ids"][1].to(device)
            attention_mask_fc = d["attention_mask"][1].to(device)
            outputs_fc = model(input_ids=input_ids_fc, attention_mask=attention_mask_fc)
            input_ids_pc = d["input_ids"][2].to(device)
            attention_mask_pc = d["attention_mask"][2].to(device)
            outputs_pc = model(input_ids=input_ids_pc, attention_mask=attention_mask_pc)

        bias_preds = (bias_outputs > cur_threshold).to(torch.float)
        preds = ((outputs - cur_x * outputs_fc - cur_y * outputs_pc) > cur_threshold).to(torch.float)

        bias_losses.append(bias_loss.item())
        bias_pred_list.append(bias_preds.tolist())
        bias_true_list.append(categories.tolist())
        
        losses.append(loss.item())
        pred_list.append(preds.tolist())
        true_list.append(categories.tolist())


        bias_loss.backward()
        nn.utils.clip_grad_norm_(bias_model.parameters(), max_norm=1.0)
        bias_optimizer.step()
        bias_scheduler.step()
        bias_optimizer.zero_grad()
            
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()

    bias_pred_list = sum(bias_pred_list, [])
    bias_true_list = sum(bias_true_list, [])
    bias_f1_mi = f1_score(y_true=bias_true_list, y_pred=bias_pred_list, average='micro')
    bias_f1_mac = f1_score(y_true=bias_true_list, y_pred=bias_pred_list, average='macro')

    pred_list = sum(pred_list, [])
    true_list = sum(true_list, [])
    
    f1_mi = f1_score(y_true=true_list, y_pred=pred_list, average='micro')
    re_mi = recall_score(y_true=true_list, y_pred=pred_list, average='micro')
    pre_mi = precision_score(y_true=true_list, y_pred=pred_list, average='micro')
    
    f1_mac = f1_score(y_true=true_list, y_pred=pred_list, average='macro')
    re_mac = recall_score(y_true=true_list, y_pred=pred_list, average='macro')
    pre_mac = precision_score(y_true=true_list, y_pred=pred_list, average='macro')
    
    result = {}

    result['bias_f1_micro'] = bias_f1_mi
    result['bias_f1_macro'] = bias_f1_mac

    result['f1_micro'] = f1_mi
    result['recall_micro'] = re_mi
    result['precision_micro'] = pre_mi
    
    result['f1_macro'] = f1_mac
    result['recall_macro'] = re_mac
    result['precision_macro'] = pre_mac

    return result, np.mean(bias_losses), np.mean(losses)
        
    #return correct_predictions.double() / n_examples, np.mean(losses)

def eval_bias_model(model, data_loader, loss_fn, device):
    model = model.eval()
    outputs = []
    true_classes = []
    losses = []
    with torch.no_grad():
        for d in data_loader:
            input_ids = d["input_ids"][0].to(device)
            attention_mask = d["attention_mask"][0].to(device)
            categories = d["categories"].to(device)
            output = model(input_ids=input_ids, attention_mask=attention_mask)
            
            loss = loss_fn(output, categories)
            losses.append(loss.item())
            outputs.append(output)
            true_classes.append(categories)


    best_threshold = [0.5 for _ in label_list]
    best_threshold = torch.tensor(best_threshold).to(device)

    ori_pred_list = []
    ori_true_list = []
    for o, categories in zip(outputs, true_classes):
        preds = (o > best_threshold).to(torch.float)
        ori_pred_list.append(preds.tolist())
        ori_true_list.append(categories.tolist())
    ori_pred_list = sum(ori_pred_list, [])
    ori_true_list = sum(ori_true_list, [])
    ori_f1_mi = f1_score(y_true=ori_true_list, y_pred=ori_pred_list, average='micro')
    ori_f1_mac = f1_score(y_true=ori_true_list, y_pred=ori_pred_list, average='macro')
    
    result = {}
    result['ori_f1_micro'] = ori_f1_mi
    result['ori_f1_macro'] = ori_f1_mac

    return result, np.mean(losses)
 
def eval_model(model, data_loader, loss_fn, device):
    model = model.eval()

    outputs = []
    outputs_fc = []
    outputs_pc = []
    true_classes = []
    with torch.no_grad():
        for d in data_loader:
            input_ids = d["input_ids"][0].to(device)
            attention_mask = d["attention_mask"][0].to(device)
            categories = d["categories"].to(device)
            
            outputs.append(model(input_ids=input_ids, attention_mask=attention_mask))
            outputs_fc.append(model(input_ids=d["input_ids"][1].to(device), attention_mask=d["attention_mask"][1].to(device)))
            outputs_pc.append(model(input_ids=d["input_ids"][2].to(device), attention_mask=d["attention_mask"][2].to(device)))
            true_classes.append(categories)


    best_threshold = [0.5 for _ in label_list]
    best_threshold = torch.tensor(best_threshold).to(device)
    Dirs = [[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0], [1.0, 1.0], [-1.0, -1.0], [1.0, -1.0], [-1.0, 1.0]]
    best_x, best_y, cmaf1_map = 0.0, 0.0, {}

    best_dev_cmaf1, best_dev_cmarec, best_dev_cmapre = -99999999, -99999999, -99999999
    best_dev_cmif1, best_dev_cmirec, best_dev_cmipre = -99999999, -99999999, -99999999
    best_mean_loss = 99999999

    ori_pred_list = []
    ori_true_list = []
    for o, o_fc, o_pc, categories in zip(outputs, outputs_fc, outputs_pc, true_classes):
        preds = (o > best_threshold).to(torch.float)
        ori_pred_list.append(preds.tolist())
        ori_true_list.append(categories.tolist())
    ori_pred_list = sum(ori_pred_list, [])
    ori_true_list = sum(ori_true_list, [])
    ori_f1_mi = f1_score(y_true=ori_true_list, y_pred=ori_pred_list, average='micro')
    ori_f1_mac = f1_score(y_true=ori_true_list, y_pred=ori_pred_list, average='macro')


    while True:
        recorded_x, recorded_y = best_x, best_y
        for i in range(len(Dirs)):
            cur_x, cur_y, step = recorded_x, recorded_y, 0
            while True:
                key = '{:.2f}_{:.2f}'.format(cur_x, cur_y)
                if key not in cmaf1_map.keys():

                    # not search the best threshold in this version
                    cur_threshold = best_threshold.clone().detach()

                    losses = []    
                    pred_list = []
                    true_list = []
                    
                    for o, o_fc, o_pc, categories in zip(outputs, outputs_fc, outputs_pc, true_classes):
                        preds = ((o - cur_x * o_fc - cur_y * o_pc) > cur_threshold).to(torch.float)

                        loss = loss_fn(o - cur_x * o_fc - cur_y * o_pc, categories)
                        pred_list.append(preds.tolist())
                        true_list.append(categories.tolist())
                        losses.append(loss.item())
        
                    pred_list = sum(pred_list, [])
                    true_list = sum(true_list, [])
                    
                    f1_mi = f1_score(y_true=true_list, y_pred=pred_list, average='micro')
                    re_mi = recall_score(y_true=true_list, y_pred=pred_list, average='micro')
                    pre_mi = precision_score(y_true=true_list, y_pred=pred_list, average='micro')
                    
                    f1_mac = f1_score(y_true=true_list, y_pred=pred_list, average='macro')
                    re_mac = recall_score(y_true=true_list, y_pred=pred_list, average='macro')
                    pre_mac = precision_score(y_true=true_list, y_pred=pred_list, average='macro')
                    

                    cmaf1_map[key] = f1_mac
                f1_mac = cmaf1_map[key]
                if f1_mac + f1_mi > best_dev_cmaf1 + best_dev_cmif1:
                    best_threshold = cur_threshold.clone().detach()
                    best_x, best_y, step = cur_x, cur_y, 0
                    best_dev_cmaf1, best_dev_cmarec, best_dev_cmapre = f1_mac, re_mac, pre_mac
                    best_dev_cmif1, best_dev_cmirec, best_dev_cmipre = f1_mi, re_mi, pre_mi
                    best_mean_loss = np.mean(losses)
                if step>=args.Beam_Search_Range:
                    break
                cur_x += Dirs[i][0] * args.Beam_Search_Step
                cur_y += Dirs[i][1] * args.Beam_Search_Step
                step += 1
        if recorded_x==best_x and recorded_y==best_y:
            break
    
    result = {}
    result['ori_f1_micro'] = ori_f1_mi
    result['ori_f1_macro'] = ori_f1_mac

    result['f1_micro'] = best_dev_cmif1
    result['recall_micro'] = best_dev_cmirec
    result['precision_micro'] = best_dev_cmipre

    result['f1_macro'] = best_dev_cmaf1
    result['recall_macro'] = best_dev_cmarec
    result['precision_macro'] = best_dev_cmapre

    result['best_threshold'] = best_threshold.tolist()
    result['best_x'] = best_x
    result['best_y'] = best_y

    return result, best_mean_loss

def get_predictions(model, data_loader, best_x, best_y, best_threshold):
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
            outputs_fc = model(input_ids=d["input_ids"][1].to(device), attention_mask=d["attention_mask"][1].to(device))
            outputs_pc = model(input_ids=d["input_ids"][2].to(device), attention_mask=d["attention_mask"][2].to(device))
            preds = ((outputs - best_x * outputs_fc - best_y * outputs_pc) > best_threshold).to(torch.float)
            sentences.extend(texts)
            predictions.extend(preds)
            prediction_probs.extend(outputs - best_x * outputs_fc - best_y * outputs_pc)
            real_values.extend(categories)

    predictions = torch.stack(predictions).cpu()
    prediction_probs = torch.stack(prediction_probs).cpu()
    real_values = torch.stack(real_values).cpu()
    return sentences, predictions, prediction_probs, real_values


def train_model(train_set, val_set, pretrained_model = 'bert-base-cased', hidden_sizes = [256, 128],
                saved_model_file = 'best_model_state.bin', saved_history_file = 'history_file.json', saved_best_threshold = 'best_threshold.json',
                epochs = 40, max_len = 256, batch_size = 8, GCE_q = 0.5, warm_up_path = None):

    # prepare dataset
    if 'roberta' in pretrained_model:
        vocab_file = os.path.join(pretrained_model, 'vocab.json')
        merges_file = os.path.join(pretrained_model, 'merges.txt')
        tokenizer = RobertaTokenizer(vocab_file, merges_file)
    else:
        tokenizer = BertTokenizer.from_pretrained(pretrained_model)

    train_data_loader = create_data_loader(train_set, tokenizer, label_list, max_len, batch_size)
    val_data_loader = create_data_loader(val_set, tokenizer, label_list, max_len, batch_size)

    # create model
    bias_model = BiasCategoryClassifier(len(label_list), pretrained_model, hidden_sizes)
    bias_model = bias_model.to(device)
    print('Bias Model hidden sizes: ', bias_model.hidden_sizes)

    model = CategoryClassifier(len(label_list), pretrained_model, hidden_sizes)
    # load warm up model
    load_path = warm_up_path
    model.load_state_dict(torch.load(load_path))
    model = model.to(device)
    print('Model hidden sizes: ', model.hidden_sizes) 

    bias_optimizer = AdamW(bias_model.parameters(), lr=2e-5, correct_bias=True)
    bias_total_steps = len(train_data_loader) * epochs
    bias_scheduler = get_linear_schedule_with_warmup(
        bias_optimizer,
        num_warmup_steps=0,
        num_training_steps=bias_total_steps
        )

    optimizer = AdamW(model.parameters(), lr=2e-5, correct_bias=True)
    total_steps = len(train_data_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=0,
        num_training_steps=total_steps
        )
    
    bias_loss_fn = GeneralizedCrossEntropy(q=GCE_q).to(device)
    loss_fn = WeightedCrossEntropy().to(device)

    history = defaultdict(list)
    best_metric = 0
    best_epoch = -1
    best_x, best_y = 0.0, 0.0
    write_single_dict_to_json_file(saved_history_file, {}, "w")
    cur_x, cur_y = 0.0, 0.0
    cur_threshold = [0.5 for _ in label_list]
    
    for epoch in range(epochs):
        print('-' * 50)
        print(f'Epoch {epoch + 1}/{epochs}')
        

        train_result, train_bias_loss, train_loss = train_epoch(bias_model, model, train_data_loader, bias_loss_fn, loss_fn, bias_optimizer, optimizer, device, bias_scheduler, scheduler, cur_threshold = cur_threshold, cur_x=cur_x, cur_y=cur_y)
        train_f1_macro = train_result['f1_macro']
        print(f"Bias Train loss: {train_bias_loss}, Train f1 macro: {train_result['bias_f1_macro']}")
        print(f'Train loss: {train_loss}, Train f1 macro: {train_f1_macro}')
        
        val_bias_result, val_bias_loss = eval_bias_model(bias_model, val_data_loader, nn.CrossEntropyLoss().to(device), device)
        print(f'Val Bias loss {val_bias_loss}, Val Bias f1 macro: {val_bias_result["ori_f1_macro"]}, Val Bias f1 micro: {val_bias_result["ori_f1_micro"]}')

        val_result, val_loss = eval_model(model, val_data_loader, nn.CrossEntropyLoss().to(device), device)

        cur_x = val_result['best_x']
        cur_y = val_result['best_y']
        cur_threshold = val_result['best_threshold']
        
        f1_macro = val_result['ori_f1_macro']
        f1_micro = val_result['ori_f1_micro']
        print(f'Val loss {val_loss}, Val f1 macro: {f1_macro}, Val f1 micro: {f1_micro}')
        
        history['train_result'].append(train_result)
        history['train_loss'].append(train_loss)
        history['val_result'].append(val_result)
        history['val_loss'].append(val_loss)
      
        if f1_macro + f1_micro > best_metric:
            torch.save(model.state_dict(), saved_model_file)
            bias_model_file = '/'.join(saved_model_file.split('/')[:-1]) + '/best_bias_model.bin'
            torch.save(bias_model.state_dict(), bias_model_file)
            json.dump(cur_threshold, open(saved_best_threshold, 'w+'))
            best_x, best_y = cur_x, cur_y
            print('Model saved. Best x: ', cur_x, ' Best y: ', cur_y)
            best_metric = f1_macro + f1_micro
            best_epoch = epoch + 1

        # save history step
        print('val_f1_macro: ', f1_macro)
        print('train_f1_mac: ', train_f1_macro)

        history_dict = {}
        history_dict['epoch'] = str(epoch + 1)
        history_dict['best_epoch'] = str(best_epoch)
        history_dict['best_metric'] = str(best_metric)
        history_dict['train_result'] = train_result
        history_dict['train_loss'] = train_loss
        history_dict['val_result'] = val_result
        history_dict['val_loss'] = val_loss
        write_single_dict_to_json_file(saved_history_file, history_dict)
        
        torch.cuda.empty_cache()
        gc.collect()
        print('-' * 50)
    
    return best_x, best_y
    
 
def test_dataset(test_set, pretrained_model = 'bert-base-cased', hidden_sizes = [256, 128],
                saved_model_file = 'best_bert_model.bin', saved_best_threshold = 'best_threshold.json',
                saved_history_file = 'best_bert_model.json', max_len = 256, batch_size = 8, best_x = 0.0, best_y = 0.0):
    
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
    
    texts, pred_list, pred_probs, true_list = get_predictions(model, test_data_loader, 0, 0, best_threshold)
   
    pred_list = pred_list.tolist()
    true_list = true_list.tolist()
    
    f1_mi = f1_score(y_true=true_list, y_pred=pred_list, average='micro')
    re_mi = recall_score(y_true=true_list, y_pred=pred_list, average='micro')
    pre_mi = precision_score(y_true=true_list, y_pred=pred_list, average='micro')
    
    f1_mac = f1_score(y_true=true_list, y_pred=pred_list, average='macro')
    re_mac = recall_score(y_true=true_list, y_pred=pred_list, average='macro')
    pre_mac = precision_score(y_true=true_list, y_pred=pred_list, average='macro')
    
    ori_result = {}
    ori_result['f1_micro'] = f1_mi
    ori_result['recall_micro'] = re_mi
    ori_result['precision_micro'] = pre_mi
    
    ori_result['f1_macro'] = f1_mac
    ori_result['recall_macro'] = re_mac
    ori_result['precision_macro'] = pre_mac
    
    print('Original result: ', ori_result)

    texts, pred_list, pred_probs, true_list = get_predictions(model, test_data_loader, best_x, best_y, best_threshold)
   
    pred_list = pred_list.tolist()
    true_list = true_list.tolist()
    
    f1_mi = f1_score(y_true=true_list, y_pred=pred_list, average='micro')
    re_mi = recall_score(y_true=true_list, y_pred=pred_list, average='micro')
    pre_mi = precision_score(y_true=true_list, y_pred=pred_list, average='micro')
    
    f1_mac = f1_score(y_true=true_list, y_pred=pred_list, average='macro')
    re_mac = recall_score(y_true=true_list, y_pred=pred_list, average='macro')
    pre_mac = precision_score(y_true=true_list, y_pred=pred_list, average='macro')
    
    cf_result = {}
    cf_result['f1_micro'] = f1_mi
    cf_result['recall_micro'] = re_mi
    cf_result['precision_micro'] = pre_mi
    
    cf_result['f1_macro'] = f1_mac
    cf_result['recall_macro'] = re_mac
    cf_result['precision_macro'] = pre_mac
    
    print('Counterfact result: ', cf_result)
    return ori_result, cf_result

def main(args):

    train_path = "Dataset/train_"+args.dataset+".json"
    val_path = "Dataset/val_"+args.dataset+".json"
    test_path = "Dataset/test_"+args.dataset+".json"
        
    train_set = read_list_from_jsonl_file(train_path)
    val_set = read_list_from_jsonl_file(val_path)
    test_set = read_list_from_jsonl_file(test_path)

    best_x, best_y = args.best_x, args.best_y
    if (args.mode == 'train'):
        if not os.path.exists(args.resume_path):
            os.makedirs(args.resume_path)
        global sample_weights
        sample_weights = {}
        for sample in train_set:
            sample_weights[sample['id']] = [0.0] * len(label_list)
        
    
        best_x, best_y = train_model(train_set, val_set, pretrained_model = args.model_name, hidden_sizes = args.hidden_size,
                                    saved_model_file = args.resume_path + '/best_bert_model.bin',
                                    saved_history_file = args.resume_path + '/best_bert_model.json',
                                    saved_best_threshold = args.resume_path + '/best_threshold.json', epochs = args.epochs,
                                    GCE_q = args.GCE_q, warm_up_path = args.warm_up_path)
    
    test_dataset(test_set, pretrained_model = args.model_name, hidden_sizes = args.hidden_size,\
                 saved_model_file = args.resume_path + '/best_bert_model.bin',
                 saved_history_file = args.resume_path + '/best_bert_model.json',
                 saved_best_threshold = args.resume_path + '/best_threshold.json',
                 max_len = args.max_length, batch_size = args.test_batch_size,
                 best_x = best_x, best_y = best_y)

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
    parser.add_argument('--Beam_Search_Range', type=int, default=20)
    parser.add_argument('--Beam_Search_Step', type=float, default=0.1)
    
    parser.add_argument('--hidden_size', action='append', type=int)
    parser.add_argument('--GCE_q', type=float, default=0.5)
    parser.add_argument('--warm_up_path', type=str, default='bert-base/20241217192038/best_bert_model.bin')

    parser.add_argument('--best_x', type=float, default=0.0)
    parser.add_argument('--best_y', type=float, default=0.0)
    parser.add_argument('--resume_path', type=str, default='bert-base/'+current_time)
    args = parser.parse_args()

    print(args)
    with open("Dataset/"+args.dataset+"_labels.pkl", "rb") as f:
        label_list = pickle.load(f)
    main(args)
    