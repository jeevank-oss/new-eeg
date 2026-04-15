# -*- coding: utf-8 -*-
"""
Created on Fri Jun 28 15:40:55 2024

@author: aq22
"""

#%%
import torch
import torch.nn as nn
from EEG_preprocessing.EEG_signal_processing import preprocess_eeg

class CNN_1D(nn.Module):
    def __init__(self):
        super(CNN_1D,self).__init__()
        self.layer1=nn.Conv1d(in_channels=129, out_channels=16, kernel_size=3,stride=1,padding=1)
        self.p1=nn.MaxPool1d(2)
        self.layer2=nn.Conv1d(16, 32,3,1,1)
        self.p2=nn.MaxPool1d(2)
        self.faltten=nn.Flatten()
        self.fc1=nn.Linear(in_features=2048, out_features=128)
        self.fc2=nn.Linear(128,2)

    def forward(self,x):
        x=self.layer1(x)
        x=self.p1(x)
        x=self.layer2(x)
        x=self.p2(x)
        x=self.faltten(x)
        fc1=self.fc1(x)
        out=self.fc2(fc1)
        return out

if __name__ == '__main__':
    fs = 256.0
    raw = torch.randn(10, 129, 256)
    raw_np = raw.numpy()
    preprocessed = preprocess_eeg(raw_np, fs)
    inp = torch.from_numpy(preprocessed.astype('float32'))

    model = CNN_1D()
    out = model(inp)
    print(out.shape)  # batch x classes