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
class BERTAC_DANN(nn.Module):

    def __init__(self):
        super(BERTAC_DANN, self).__init__()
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
        
        #combine FNN
        self.fc1 = nn.Linear(768, 768)
        self.relu1 = nn.ReLU() 
        self.fc2 = nn.Linear(768, 768)
        self.relu2 = nn.ReLU() 
        self.fc3 = nn.Linear(2*768, 768)
        self.relu3 = nn.ReLU() 
        self.fc4 = nn.Linear(768, 768)
        self.relu4 = nn.ReLU() 
        self.fc5 = nn.Linear(768, 768)
        self.relu5 = nn.ReLU() 
        
        #Main Classifier
        self.fc6 = nn.Linear(768, 100)
        self.relu6 = nn.ReLU() 
        self.fc7 = nn.Linear(100, 2) #change 2 to output dimensions
        self.lsm1 = nn.LogSoftmax(dim=1)
        
        #domain Classifier
        self.fc8 = nn.Linear(768, 100)
        self.relu8 = nn.ReLU() 
        self.fc9 = nn.Linear(100, 2) #change 2 to output dimensions
        self.lsm2 = nn.LogSoftmax(dim=1)
        
    def forward(self,alpha,
          input_ids=None,
          attention_mask=None,
          token_type_ids=None,
          position_ids=None,
          head_mask=None,
          inputs_embeds=None):
          #next_sentence_label=None):
        
        #BERT
        input_ids_art = input_ids[0]
        attention_mask_art = attention_mask[0]
        token_type_ids_art = token_type_ids[0]
        x1 = self.bert(input_ids_art,
                       attention_mask=attention_mask_art,
                       token_type_ids=token_type_ids_art)
        x1 = x1[1]
        
        #BERTweet
        input_ids_comm = input_ids[1]
        attention_mask_comm = attention_mask[1]
        token_type_ids_comm = token_type_ids[1]
        x2 = self.bertweet(input_ids_comm,
                           attention_mask=attention_mask_comm,
                           token_type_ids=token_type_ids_comm)
        x2 = x2[1]
        x1 = self.fc1(x1)
        x1 = self.relu1(x1)
        x2 = self.fc2(x2)
        x2 = self.relu2(x2)
        x3 = torch.cat((x1,x2),dim = 1)
        x3 = self.fc3(x3)
        x3 = self.relu3(x3)
        x3 = self.fc4(x3)
        x3 = self.relu4(x3)
        x3 = self.fc5(x3)
        x3 = self.relu5(x3)
        #Main classfier 
        cls_out = self.fc6(x3)
        cls_out = self.relu6(cls_out)
        cls_out = self.fc7(cls_out)
        cls_out = self.lsm1(cls_out)
        #domain clsssifier
        dom_out = ReverseLayerF.apply(x3, alpha)
        dom_out = self.fc8(dom_out)
        dom_out = self.relu8(dom_out)
        dom_out = self.fc9(dom_out)
        dom_out = self.lsm2(dom_out)
        
        return cls_out, dom_out
