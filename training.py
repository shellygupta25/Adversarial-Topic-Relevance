import pandas as pd
import pickle
import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer, AutoModelWithLMHead
import numpy as np
from BERTAC_DANN_utils import prepare_TREC_art_data, prepare_TREC_comm_data, prepare_reddit_art_data, prepare_reddit_comm_data, TRECDataset, RedditDataset
from BERTAC_DANN_model_reshape_hidden_layer import BERTAC_DANN_hidden_layer_reshape
from transformers import BertModel
from torch import optim
from torch.utils.data import DataLoader, RandomSampler, Dataset, SequentialSampler
from torch.autograd import Function
import sklearn
from sklearn.model_selection import train_test_split
from itertools import cycle
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

#parameters
art_lenn = 64
comm_len = 32
exp_no = 0
train_bert_till_epoch = 10
drop_rate = 0.2
reddit_file = 'BERTAC_DANN_reddit_data_exp_2'

TREC_file = 'BERTAC_DANN_TREC_data_exp_'+str(exp_no)
best_model_destination = './results/best_model_final_BERTAC_DANN_reshape_grad_'+str(train_bert_till_epoch)+'_dropout_'+str(int(drop_rate*100))+'_'+str(art_lenn)+"_"+str(comm_len)+"_exp_"+str(exp_no)+'.pt'
best_model_results = './results/best_result_final_BERTAC_DANN_reshape_grad_'+str(train_bert_till_epoch)+'_dropout_'+str(int(drop_rate*100))+'_'+str(art_lenn)+"_"+str(comm_len)+"_exp_"+str(exp_no)+'.txt'
last_model_destination = 'temp_files/model_final_BERTAC_DANN_reshape_grad_'+str(train_bert_till_epoch)+'_dropout_'+str(int(drop_rate*100))+'_'+str(art_lenn)+"_"+str(comm_len)+"_exp_"+str(exp_no)+'.pt'
last_model_results = 'temp_files/result_final_BERTAC_DANN_reshape_grad_'+str(train_bert_till_epoch)+'_dropout_'+str(int(drop_rate*100))+'_'+str(art_lenn)+"_"+str(comm_len)+"_exp_"+str(exp_no)+'.txt'
start_epoch = 0
seed = 1
lr = 2e-5 
eps = 1e-8
epochs = 100
batch_size = 32
out_dim = 2 # num of classes
alpha = 1e-3
val_best_acc = 0.798

# Load reddit data
dbfile = open(reddit_file,'rb')
target_dataset = pickle.load(dbfile)
# Load TREC data
dbfile = open(TREC_file,'rb')
source_dataset = pickle.load(dbfile)

source_train, source_val = train_test_split(source_dataset, test_size=0.1, random_state=seed)
                                            
# making dataset compatible for BERTAC-DANN
input_ids_qa, attention_masks_qa,token_type_ids_qa = prepare_reddit_art_data(target_dataset,art_lenn)
train_dataset_art_target = RedditDataset(input_ids_qa, attention_masks_qa,token_type_ids_qa)

input_ids_qa, attention_masks_qa,token_type_ids_qa = prepare_reddit_comm_data(target_dataset,comm_len)
train_dataset_comm_target = RedditDataset(input_ids_qa, attention_masks_qa, token_type_ids_qa)

input_ids_qa, attention_masks_qa, token_type_ids_qa,labels_qa = prepare_TREC_art_data(source_train,art_lenn)
train_dataset_art_source = TRECDataset(input_ids_qa, attention_masks_qa, token_type_ids_qa,labels_qa)

input_ids_qa, attention_masks_qa,token_type_ids_qa, labels_qa = prepare_TREC_comm_data(source_train,comm_len)
train_dataset_comm_source = TRECDataset(input_ids_qa, attention_masks_qa,token_type_ids_qa, labels_qa)

input_ids_qa, attention_masks_qa, token_type_ids_qa,labels_qa = prepare_TREC_art_data(source_val,art_lenn)
val_dataset_art_source = TRECDataset(input_ids_qa, attention_masks_qa, token_type_ids_qa,labels_qa)

input_ids_qa, attention_masks_qa,token_type_ids_qa, labels_qa = prepare_TREC_comm_data(source_val,comm_len)
val_dataset_comm_source = TRECDataset(input_ids_qa, attention_masks_qa,token_type_ids_qa, labels_qa)

dataloader_comm_target =  DataLoader(dataset=train_dataset_comm_target, 
                            batch_size=batch_size, 
                            sampler=SequentialSampler(train_dataset_comm_target))
dataloader_art_target =  DataLoader(dataset=train_dataset_art_target, 
                            batch_size=batch_size, 
                            sampler=SequentialSampler(train_dataset_art_target))

dataloader_comm_source =  DataLoader(dataset=train_dataset_comm_source, 
                            batch_size=batch_size, 
                            sampler=SequentialSampler(train_dataset_comm_source))
dataloader_art_source =  DataLoader(dataset=train_dataset_art_source, 
                            batch_size=batch_size, 
                            sampler=SequentialSampler(train_dataset_art_source))

val_comm_source =  DataLoader(dataset=val_dataset_comm_source, 
                              batch_size=len(val_dataset_comm_source),
                              sampler=SequentialSampler(val_dataset_comm_source))
val_art_source =  DataLoader(dataset=val_dataset_art_source, 
                             batch_size=len(val_dataset_art_source),
                             sampler=SequentialSampler(val_dataset_art_source))
                             
                             
# creating instance of the model
model = torch.load(last_model_destination)
loss_class = torch.nn.NLLLoss()
loss_domain = torch.nn.NLLLoss()
optimizer = optim.Adam(model.parameters(), lr=lr, eps=eps)

#training begins
train_df_shape = len(source_train)
for epoch in range(start_epoch+1,train_bert_till_epoch):
    class_batch_loss = 0
    domain_batch_loss = 0
    batch_acc = 0
    print(epoch)
    len_dataloader = min(len(dataloader_art_source), len(dataloader_art_target))
  # iterate the QA and the AQ inputs simultaneously
    for step, combined_batch in enumerate(zip(dataloader_art_source,
                                              dataloader_comm_source,
                                              cycle(dataloader_art_target),
                                              cycle(dataloader_comm_target))):
        s_art_batch, s_comm_batch, t_art_batch, t_comm_batch= combined_batch

        # training on source data
        model.train()
        inputs = {
            "input_ids": [s_art_batch[0], s_comm_batch[0]],
            "attention_mask": [s_art_batch[1], s_comm_batch[1]],
            "token_type_ids": [s_art_batch[2], s_comm_batch[2]],
        }
        class_output, domain_output = model(alpha=alpha,**inputs)
        class_label = s_art_batch[3]
        err_s_label = loss_class(class_output, class_label)
        domain_label = torch.zeros(s_art_batch[1].shape[0])
        domain_label = domain_label.long()
        err_s_domain = loss_domain(domain_output, domain_label)
        # training on target data
        inputs = {
            "input_ids": [t_art_batch[0], t_comm_batch[0]],
            "attention_mask": [t_art_batch[1], t_comm_batch[1]],
            "token_type_ids": [t_art_batch[2], t_comm_batch[2]],
        }
        _ , domain_output = model(alpha=alpha,**inputs)
        domain_label = torch.ones(t_art_batch[1].shape[0])
        domain_label = domain_label.long()
        err_t_domain = loss_domain(domain_output, domain_label)
        loss = err_t_domain + err_s_domain + err_s_label
        
        # backpass
        loss.backward()
        # re-calculate the weights
        optimizer.step()
        # again set the grads to 0 for next epoch
        model.zero_grad()
        
        #calculating reporting accuracy and loss
        class_batch_loss +=  err_s_label
        domain_batch_loss += (err_t_domain + err_s_domain)
        class_output = torch.max(class_output, 1)[1]
        train_acc = accuracy_score(class_output, class_label)
        batch_acc += train_acc
        break
    class_batch_loss = class_batch_loss/round(train_df_shape/batch_size)
    domain_batch_loss = domain_batch_loss/round(train_df_shape/batch_size)
    epoch_acc = batch_acc/round(train_df_shape/batch_size)
    print('Epoch {}: train class loss: {} , train domain loss: {} , train acc: {}'.
          format(epoch, class_batch_loss, domain_batch_loss, epoch_acc))
    
    
    #############Validation############3
    model.eval()
    for val_data in zip(val_art_source, val_comm_source):
        s_art_batch, s_comm_batch = val_data
        inputs = {
                "input_ids": [s_art_batch[0], s_comm_batch[0]],
                "attention_mask": [s_art_batch[1], s_comm_batch[1]],
                "token_type_ids": [s_art_batch[2], s_comm_batch[2]]
        }
        val_label = s_art_batch[3]
        val_pred, _ = model(alpha=alpha,**inputs)
        val_loss = loss_class(val_pred, val_label)
        val_pred = torch.max(val_pred, 1)[1]
        val_acc = accuracy_score(val_pred, val_label)
        #val_wacc = weighted_accuracy(val_pred, val_label)
        val_cm = confusion_matrix(val_label, val_pred)
        val_cr = classification_report(val_label, val_pred)
        print('Epoch {}: val loss: {} , val acc: {}'.format(epoch, val_loss.item(), val_acc))
        print("validation confusion matrix: \n",val_cm)
        print("validation classification report:\n",val_cr)    
        
    #saving last model just in case i have to restart program
    torch.save(model,last_model_destination)
    f = open(last_model_results, "a")
    f.write('\nModel Saved at epoch: ' + str(epoch) + '\n' +
            '======================== Training ======================== \n' +
            'Training Class loss: ' + str(class_batch_loss) + '\n' +
            'Training Domain loss: ' + str(domain_batch_loss) + '\n' +
            'Training class accuracy: ' + str(epoch_acc) + '\n' +
            '======================== Validation ======================== \n' +
            'Validation Class loss: ' + str(val_loss.item()) + '\n' +
            'Validation class accuracy: ' + str(val_acc) + '\n' +
            'Validation Confusion Matrix: ' + '\n' + str(val_cm) + '\n' +
            'Validation classification report: ' + '\n' + str(val_cr))
    f.close()  
    
    # Save best model + results
    if (val_acc > val_best_acc):
        val_best_acc = val_acc
        torch.save(model,best_model_destination)
        f = open(best_model_results, "w")
        f.write('\nBest Model Saved at epoch: ' + str(epoch) + '\n' +
                '======================== Training ======================== \n' +
                'Training Class loss: ' + str(class_batch_loss) + '\n' +
                'Training Domain loss: ' + str(domain_batch_loss) + '\n' +
                'Training class accuracy: ' + str(epoch_acc) + '\n' +
                '======================== Validation ======================== \n' +
                'Validation Class loss: ' + str(val_loss.item()) + '\n' +
                'Validation class accuracy: ' + str(val_acc) + '\n' +
                'Validation Confusion Matrix: ' + '\n' + str(val_cm) + '\n' +
                'Validation classification report: ' + '\n' + str(val_cr))
        f.close()
    

print('----> Done training and validation while BERT finetuning')
print()
#setting BERT gradient 0
for name, param in model.bert.named_parameters():
    if 'classifier' not in name: # classifier layer
        param.requires_grad = False
for name, param in model.bertweet.named_parameters():
    if 'classifier' not in name: # classifier layer
        param.requires_grad = False
optimizer = optim.Adam(model.parameters(), lr=lr, eps=eps)

#training excluding BERT
if (start_epoch+1 > train_bert_till_epoch):
    epoch_new = start_epoch + 1
else:
    epoch_new = train_bert_till_epoch
    
for epoch in range(epoch_new,epochs):
    class_batch_loss = 0
    domain_batch_loss = 0
    batch_acc = 0
    print(epoch)
    len_dataloader = min(len(dataloader_art_source), len(dataloader_art_target))
  # iterate the QA and the AQ inputs simultaneously
    for step, combined_batch in enumerate(zip(dataloader_art_source,
                                              dataloader_comm_source,
                                              cycle(dataloader_art_target),
                                              cycle(dataloader_comm_target))):
        s_art_batch, s_comm_batch, t_art_batch, t_comm_batch= combined_batch

        # training on source data
        model.train()
        inputs = {
            "input_ids": [s_art_batch[0], s_comm_batch[0]],
            "attention_mask": [s_art_batch[1], s_comm_batch[1]],
            "token_type_ids": [s_art_batch[2], s_comm_batch[2]],
        }
        class_output, domain_output = model(alpha=alpha,**inputs)
        class_label = s_art_batch[3]
        err_s_label = loss_class(class_output, class_label)
        domain_label = torch.zeros(s_art_batch[1].shape[0])
        domain_label = domain_label.long()
        err_s_domain = loss_domain(domain_output, domain_label)
        # training on target data
        inputs = {
            "input_ids": [t_art_batch[0], t_comm_batch[0]],
            "attention_mask": [t_art_batch[1], t_comm_batch[1]],
            "token_type_ids": [t_art_batch[2], t_comm_batch[2]],
        }
        _ , domain_output = model(alpha=alpha,**inputs)
        domain_label = torch.ones(t_art_batch[1].shape[0])
        domain_label = domain_label.long()
        err_t_domain = loss_domain(domain_output, domain_label)
        loss = err_t_domain + err_s_domain + err_s_label
        
        # backpass
        loss.backward()
        # re-calculate the weights
        optimizer.step()
        # again set the grads to 0 for next epoch
        model.zero_grad()
        
        #calculating reporting accuracy and loss
        class_batch_loss +=  err_s_label
        domain_batch_loss += (err_t_domain + err_s_domain)
        class_output = torch.max(class_output, 1)[1]
        train_acc = accuracy_score(class_output, class_label)
        batch_acc += train_acc
    
    class_batch_loss = class_batch_loss/round(train_df_shape/batch_size)
    domain_batch_loss = domain_batch_loss/round(train_df_shape/batch_size)
    epoch_acc = batch_acc/round(train_df_shape/batch_size)
    print('Epoch {}: train class loss: {} , train domain loss: {} , train acc: {}'.
          format(epoch, class_batch_loss, domain_batch_loss, epoch_acc))
    
    
    #############Validation############3
    model.eval()
    for val_data in zip(val_art_source, val_comm_source):
        s_art_batch, s_comm_batch = val_data
        inputs = {
                "input_ids": [s_art_batch[0], s_comm_batch[0]],
                "attention_mask": [s_art_batch[1], s_comm_batch[1]],
                "token_type_ids": [s_art_batch[2], s_comm_batch[2]]
        }
        val_label = s_art_batch[3]
        val_pred, _ = model(alpha=alpha,**inputs)
        val_loss = loss_class(val_pred, val_label)
        val_pred = torch.max(val_pred, 1)[1]
        val_acc = accuracy_score(val_pred, val_label)
        #val_wacc = weighted_accuracy(val_pred, val_label)
        val_cm = confusion_matrix(val_label, val_pred)
        val_cr = classification_report(val_label, val_pred)
        print('Epoch {}: val loss: {} , val acc: {}'.format(epoch, val_loss.item(), val_acc))
        print("validation confusion matrix: \n",val_cm)
        print("validation classification report:\n",val_cr)    
 
    #saving last model just in case i have to restart program
    torch.save(model,last_model_destination)
    f = open(last_model_results, "a")
    f.write('\nModel Saved at epoch: ' + str(epoch) + '\n' +
            '======================== Training ======================== \n' +
            'Training Class loss: ' + str(class_batch_loss) + '\n' +
            'Training Domain loss: ' + str(domain_batch_loss) + '\n' +
            'Training class accuracy: ' + str(epoch_acc) + '\n' +
            '======================== Validation ======================== \n' +
            'Validation Class loss: ' + str(val_loss.item()) + '\n' +
            'Validation class accuracy: ' + str(val_acc) + '\n' +
            'Validation Confusion Matrix: ' + '\n' + str(val_cm) + '\n' +
            'Validation classification report: ' + '\n' + str(val_cr))
    f.close()  
    # Save best model + results
    if (val_acc > val_best_acc):
        val_best_acc = val_acc
        torch.save(model,best_model_destination)
        f = open(best_model_results, "w")
        f.write('\nBest Model Saved at epoch: ' + str(epoch) + '\n' +
                '======================== Training ======================== \n' +
                'Training Class loss: ' + str(class_batch_loss) + '\n' +
                'Training Domain loss: ' + str(domain_batch_loss) + '\n' +
                'Training class accuracy: ' + str(epoch_acc) + '\n' +
                '======================== Validation ======================== \n' +
                'Validation Class loss: ' + str(val_loss.item()) + '\n' +
                'Validation class accuracy: ' + str(val_acc) + '\n' +
                'Validation Confusion Matrix: ' + '\n' + str(val_cm) + '\n' +
                'Validation classification report: ' + '\n' + str(val_cr))
        f.close()

print('----> Done training and validation')
print()
