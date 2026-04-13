import torch
import torch.nn as nn
import torch.nn.functional as F
from tcformer import TCFormerModule

class Encoder(nn.Module):
    def __init__(self, model='tcformer'):
        super(Encoder, self).__init__()
        if (model == 'tcformer'):
            self.model = TCFormerModule(
                        n_channels= 14,
                        n_classes = 0,
                        F1 = 16,
                        temp_kernel_lengths=(16, 32, 64),
                        pool_length_1 = 8,
                        pool_length_2 = 7,
                        D = 2,
                        dropout_conv = 0.3,
                        d_group = 16,
                        tcn_depth = 2,
                        kernel_length_tcn = 4,
                        dropout_tcn = 0.3,
                        use_group_attn = True,
                        kv_heads = 4,
                        q_heads = 8,
                        trans_dropout = 0.4,
                        drop_path_max = 0.25,
                        trans_depth = 5,
                        )
        self.flatten = nn.Flatten()

    def forward(self,x):
        x = self.model(x)
        x = self.flatten(x)
        return x


class projectionHead(nn.Module):
    def __init__(self, x_shape):
        super(projectionHead, self).__init__()

        self.projector = nn.Sequential(
            nn.Linear(x_shape[-1], x_shape[-1]),
            nn.ReLU(),
            nn.Linear(x_shape[-1], 128)
        )


    def forward(self, x):
        output = self.projector(x)
        return output


class contrastiveLoss(nn.Module):
    def __init__(self,
                 hidden_norm=True,
                 temperature=1.0,
                 weights=1.0,
                 LARGE_NUM=1e9):
        super().__init__()
        self.hidden_norm = hidden_norm
        self.temperature = temperature
        self.weights = weights
        self.LARGE_NUM = LARGE_NUM

    def forward(self, hidden):
        if self.hidden_norm:
            hidden = F.normalize(hidden, 2, -1)
        hidden1, hidden2 = torch.split(hidden, hidden.shape[0] // 2, 0)
        batch_size = hidden1.shape[0]

        hidden1_large = hidden1.transpose(1, 0)
        hidden2_large = hidden2.transpose(1, 0)
        labels = torch.arange(0, batch_size)
        masks = F.one_hot(torch.arange(0, batch_size), batch_size).float()
        if torch.cuda.is_available():
            labels = labels.cuda()
            masks = masks.cuda()

        logits_aa = torch.matmul(hidden1, hidden1_large) / self.temperature
        logits_aa = logits_aa - masks * self.LARGE_NUM
        logits_bb = torch.matmul(hidden2, hidden2_large) / self.temperature
        logits_bb = logits_bb - masks * self.LARGE_NUM
        logits_ab = torch.matmul(hidden1, hidden2_large) / self.temperature
        logits_ba = torch.matmul(hidden2, hidden1_large) / self.temperature

        logits_a = torch.cat((logits_ab, logits_aa), 1)
        logits_b = torch.cat((logits_ba, logits_bb), 1)

        loss_a = F.cross_entropy(logits_a, labels) * self.weights
        loss_b = F.cross_entropy(logits_b, labels) * self.weights
        loss = loss_a + loss_b
        return loss

