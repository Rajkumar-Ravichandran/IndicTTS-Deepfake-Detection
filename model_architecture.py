"""Neural network architecture for audio deepfake detection."""

import torch
import torch.nn as nn


class LightDeepfakeDetectionModel(nn.Module):
    def __init__(self, n_mels=64, n_mfcc=20):
        super(LightDeepfakeDetectionModel, self).__init__()

        self.mel_conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.mel_in1 = nn.InstanceNorm2d(16)
        self.mel_conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.mel_in2 = nn.InstanceNorm2d(32)

        self.mfcc_conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.mfcc_in1 = nn.InstanceNorm2d(16)

        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(0.3)
        self.relu = nn.ReLU()
        self.adaptive_pool = nn.AdaptiveAvgPool2d((1, 1))

        self.fc1 = nn.Linear(32 + 16 + 1, 64)
        self.layer_norm = nn.LayerNorm(64)
        self.fc2 = nn.Linear(64, 1)

    def forward(self, mel_specs, mfccs, zcrs):
        x_mel = self.relu(self.mel_in1(self.mel_conv1(mel_specs)))
        x_mel = self.pool(x_mel)
        x_mel = self.relu(self.mel_in2(self.mel_conv2(x_mel)))
        x_mel = self.pool(x_mel)
        x_mel = self.adaptive_pool(x_mel).view(x_mel.size(0), -1)

        x_mfcc = self.relu(self.mfcc_in1(self.mfcc_conv1(mfccs)))
        x_mfcc = self.pool(x_mfcc)
        x_mfcc = self.adaptive_pool(x_mfcc).view(x_mfcc.size(0), -1)

        zcrs_mean = zcrs.mean(dim=1).unsqueeze(1)
        combined = torch.cat([x_mel, x_mfcc, zcrs_mean], dim=1)

        x = self.fc1(combined)
        x = self.layer_norm(x)
        x = self.relu(x)
        x = self.dropout(x)
        return self.fc2(x)
