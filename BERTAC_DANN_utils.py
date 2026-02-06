import pandas as pd
import pickle
import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer, AutoModelWithLMHead
import numpy as np
from transformers import BertForSequenceClassification,BertPreTrainedModel, BertConfig, BertModel, BertTokenizer, AdamW
from transformers import BertModel
from torch import optim
from torch.utils.data import DataLoader, RandomSampler, Dataset, SequentialSampler
from torch.autograd import Function





def prepare_TREC_art_data(dataset,qlen):
    BERT_tokenizer = BertTokenizer.from_pretrained("bert-base-cased")
    input_ids, attention_masks,token_type_ids = [], [], []
    labels = []
    for point in dataset:
        q, _ , _ = point
        encoded_dict = BERT_tokenizer.encode_plus(
          q,  # Sentence 1 to encode.
          add_special_tokens=True,  # Add '[CLS]' and '[SEP]'
          max_length=qlen,  # Pad & truncate all sentences.
          pad_to_max_length=True,
          return_attention_mask=True,  # Construct attn. masks.
          return_tensors='pt',  # Return pytorch tensors.
          truncation=True
        )
        #print(encoded_dict)
        input_ids.append(encoded_dict["input_ids"])
        attention_masks.append(encoded_dict["attention_mask"])
        token_type_ids.append(encoded_dict["token_type_ids"])
        labels.append(point[-1])
    input_ids = torch.cat(input_ids, dim=0)
    attention_masks = torch.cat(attention_masks, dim=0)
    token_type_ids = torch.cat(token_type_ids, dim=0)
    return input_ids, attention_masks, token_type_ids, labels

def prepare_TREC_comm_data(dataset,qlen):
    BERTweet_tokenizer = AutoTokenizer.from_pretrained("vinai/bertweet-base", use_fast=False)
    input_ids, attention_masks,token_type_ids = [], [], []
    labels = []
    for point in dataset:
        _, q , _ = point
        encoded_dict = BERTweet_tokenizer.encode_plus(
          q,  # Sentence 1 to encode.
          #add_special_tokens=True,  # Add '[CLS]' and '[SEP]'
          max_length=qlen,  # Pad & truncate all sentences.
          pad_to_max_length=True,
          return_attention_mask=True,  # Construct attn. masks.
          return_tensors='pt',  # Return pytorch tensors.
          truncation=True
        )
        
        input_ids.append(encoded_dict["input_ids"])
        attention_masks.append(encoded_dict["attention_mask"])
        token_type_ids.append(encoded_dict["token_type_ids"])
        labels.append(point[-1])
    input_ids = torch.cat(input_ids, dim=0)
    attention_masks = torch.cat(attention_masks, dim=0)
    token_type_ids = torch.cat(token_type_ids, dim=0)
    return input_ids, attention_masks, token_type_ids, labels

def prepare_reddit_art_data(dataset,qlen):
    BERT_tokenizer = BertTokenizer.from_pretrained("bert-base-cased")
    input_ids, attention_masks,token_type_ids = [], [], []
    #labels = []
    for point in dataset:
        q, _ = point
        encoded_dict = BERT_tokenizer.encode_plus(
          q,  # Sentence 1 to encode.
          add_special_tokens=True,  # Add '[CLS]' and '[SEP]'
          max_length=qlen,  # Pad & truncate all sentences.
          pad_to_max_length=True,
          return_attention_mask=True,  # Construct attn. masks.
          return_tensors='pt',  # Return pytorch tensors.
          truncation=True
        )
        #print(encoded_dict)
        input_ids.append(encoded_dict["input_ids"])
        attention_masks.append(encoded_dict["attention_mask"])
        token_type_ids.append(encoded_dict["token_type_ids"])
        #labels.append(point[-1])
    input_ids = torch.cat(input_ids, dim=0)
    attention_masks = torch.cat(attention_masks, dim=0)
    token_type_ids = torch.cat(token_type_ids, dim=0)
    return input_ids, attention_masks, token_type_ids #, labels

def prepare_reddit_comm_data(dataset,qlen):
    BERTweet_tokenizer = AutoTokenizer.from_pretrained("vinai/bertweet-base", use_fast=False)
    input_ids, attention_masks,token_type_ids = [], [], []
    #labels = []
    for point in dataset:
        _, q  = point
        encoded_dict = BERTweet_tokenizer.encode_plus(
          q,  # Sentence 1 to encode.
          #add_special_tokens=True,  # Add '[CLS]' and '[SEP]'
          max_length=qlen,  # Pad & truncate all sentences.
          pad_to_max_length=True,
          return_attention_mask=True,  # Construct attn. masks.
          return_tensors='pt',  # Return pytorch tensors.
          truncation=True
        )
        
        input_ids.append(encoded_dict["input_ids"])
        attention_masks.append(encoded_dict["attention_mask"])
        token_type_ids.append(encoded_dict["token_type_ids"])
        #labels.append(point[-1])
    input_ids = torch.cat(input_ids, dim=0)
    attention_masks = torch.cat(attention_masks, dim=0)
    token_type_ids = torch.cat(token_type_ids, dim=0)
    return input_ids, attention_masks, token_type_ids #, labels

class TRECDataset(Dataset):
  
    def __init__(self, input_ids, attention_masks, token_type_ids, labels=None):
        self.input_ids = np.array(input_ids)
        self.attention_masks = np.array(attention_masks)
        self.token_type_ids = np.array(token_type_ids)
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __getitem__(self, index):
        return self.input_ids[index], self.attention_masks[index], self.token_type_ids[index], self.labels[index]

    def __len__(self):
        return self.input_ids.shape[0]
    
class RedditDataset(Dataset):
  
    def __init__(self, input_ids, attention_masks, token_type_ids):
        self.input_ids = np.array(input_ids)
        self.attention_masks = np.array(attention_masks)
        self.token_type_ids = np.array(token_type_ids)
        #self.labels = torch.tensor(labels, dtype=torch.long)

    def __getitem__(self, index):
        return self.input_ids[index], self.attention_masks[index], self.token_type_ids[index] #, self.labels[index]

    def __len__(self):
        return self.input_ids.shape[0]
