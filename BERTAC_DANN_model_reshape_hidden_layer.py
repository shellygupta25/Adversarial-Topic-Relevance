import pandas as pd
import pickle
import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer, AutoModelWithLMHead
import numpy as np
#from transformers import BertForSequenceClassification,BertPreTrainedModel, BertConfig, BertModel, BertTokenizer, AdamW
from transformers import BertModel
from torch import optim
from torch.utils.data import DataLoader, RandomSampler, Dataset, SequentialSampler
from torch.autograd import Function

class ReverseLayerF(Function):

    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha

        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        output = grad_output.neg() * ctx.alpha

        return output, None
    
    
# BERTAC-DANN model
class BERTAC_DANN_hidden_layer_reshape(nn.Module):

    def __init__(self,art_len,comm_len,dropout_rate = 0.2):
        super(BERTAC_DANN_hidden_layer_reshape, self).__init__()
        #article BERT
        self.bert = BertModel.from_pretrained('bert-base-uncased')
        
        #freezing layers for faster training
        for name, param in self.bert.named_parameters():
            if 'classifier' not in name: # classifier layer
                param.requires_grad = False

        for name, param in self.bert.named_parameters():
            if 'bert.pooler' in name: # pooler
                param.requires_grad = True

        for name, param in self.bert.named_parameters():
            if 'bert.encoder.layer.11' in name: # layer 11
                param.requires_grad = True

        for name, param in self.bert.named_parameters():
            if 'bert.encoder.layer.10' in name: #  layer 10
                param.requires_grad = True

        for name, param in self.bert.named_parameters():
            if 'bert.encoder.layer.9' in name: #  layer 9
                param.requires_grad = True
        
        #Post BERTweet
        self.bertweet = AutoModel.from_pretrained("vinai/bertweet-base")
        
        #freezing layers for faster training
        for name, param in self.bertweet.named_parameters():
            if 'classifier' not in name: # classifier layer
                param.requires_grad = False

        for name, param in self.bertweet.named_parameters():
            if 'bert.pooler' in name: # pooler
                param.requires_grad = True

        for name, param in self.bertweet.named_parameters():
            if 'bert.encoder.layer.11' in name: # layer 11
                param.requires_grad = True

        for name, param in self.bertweet.named_parameters():
            if 'bert.encoder.layer.10' in name: #  layer 10
                param.requires_grad = True

        for name, param in self.bertweet.named_parameters():
            if 'bert.encoder.layer.9' in name: #  layer 9
                param.requires_grad = True
        self.fc1 = nn.Linear(art_len*768, 5000)
        self.drop1 = nn.Dropout(p = dropout_rate)
        self.relu1 = nn.ReLU() 
        self.fc2 = nn.Linear(comm_len*768, 5000)
        self.drop2 = nn.Dropout(p=dropout_rate)
        self.relu2 = nn.ReLU() 
        self.fc3 = nn.Linear(10000, 768)
        self.drop3 = nn.Dropout(p=dropout_rate)
        self.relu3 = nn.ReLU() 
        self.fc4 = nn.Linear(768, 768)
        self.drop4 = nn.Dropout(p=dropout_rate)
        self.relu4 = nn.ReLU() 
        self.fc5 = nn.Linear(768, 768)
        self.drop5 = nn.Dropout(p=dropout_rate)
        self.relu5 = nn.ReLU() 
        
        #Main Classifier
        self.fc6 = nn.Linear(768, 100)
        self.drop6 = nn.Dropout(p=dropout_rate)
        self.relu6 = nn.ReLU() 
        self.fc7 = nn.Linear(100, 2) #change 2 to output dimensions
        self.lsm1 = nn.LogSoftmax(dim=1)
        
        #domain Classifier
        self.fc8 = nn.Linear(768, 100)
        self.drop8 = nn.Dropout(p=dropout_rate)
        self.relu8 = nn.ReLU() 
        self.fc9 = nn.Linear(100, 2) #change 2 to output dimensions
        self.lsm2 = nn.LogSoftmax(dim=1)
        
    def forward(self,alpha,
          input_ids_art=None,
          input_ids_comm=None):
        
        #BERT
        x1 = self.bert(input_ids_art)
        x1 = torch.flatten(x1[0], start_dim=1)
        x1 = self.fc1(x1)
        x1 = self.drop1(x1)
        x1 = self.relu1(x1)
        
        #BERTweet
        x2 = self.bertweet(input_ids_comm)
        x2 = torch.flatten(x2[0], start_dim=1)
        x2 = self.fc2(x2)
        x2 = self.drop2(x2)
        x2 = self.relu2(x2)
       
        x3 = torch.cat((x1,x2),dim = 1)
        x3 = self.fc3(x3)
        x3 = self.drop3(x3)
        x3 = self.relu3(x3)
        x3 = self.fc4(x3)
        x3 = self.drop4(x3)
        x3 = self.relu4(x3)
        x3 = self.fc5(x3)
        x3 = self.drop5(x3)
        x3 = self.relu5(x3)
        #Main classfier 
        cls_out = self.fc6(x3)
        cls_out = self.drop6(cls_out)
        cls_out = self.relu6(cls_out)
        cls_out = self.fc7(cls_out)
        cls_out = self.lsm1(cls_out)
        #domain clsssifier
        dom_out = ReverseLayerF.apply(x3, alpha)
        dom_out = self.fc8(dom_out)
        dom_out = self.drop8(dom_out)
        dom_out = self.relu8(dom_out)
        dom_out = self.fc9(dom_out)
        dom_out = self.lsm2(dom_out)
        
        return cls_out, dom_out
