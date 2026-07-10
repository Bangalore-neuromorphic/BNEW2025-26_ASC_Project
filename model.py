import torch
import torch.nn as nn
import torch.nn.functional as F

import snntorch as snn
from snntorch import surrogate

from tqdm import tqdm

class SNNSPD(nn.Module):
    def __init__(
        self,
        num_ch=1,
        num_input=24,
        num_hidden=[16, 2],
        beta=0.5,
        reset = 'none'
    ):
        super().__init__()
        self.num_ch = num_ch
        self.num_input = num_input
        self.fc1 = nn.Linear(num_ch*num_input, num_hidden[0])
        self.lif1 = snn.Leaky(beta=beta, learn_beta=False, reset_mechanism=reset)
        self.fc2 = nn.Linear(num_hidden[0], num_hidden[1])
        self.lif2 = snn.Leaky(beta=beta, learn_beta=False, reset_mechanism=reset)

    def forward(self, x):
        out_rec = []
        mem1 = self.lif1.reset_mem()
        mem2 = self.lif2.reset_mem()

        for step in range(x.size(1)-self.num_input+1):
            if self.num_input == 1:
                out1 = self.fc1(x[:,step])
            else:
                if self.num_ch == 1:
                    out1 = self.fc1(x[:,step:step+self.num_input, 0])
                elif self.num_ch ==2 :
                    out1 = self.fc1(x[:,step:step+self.num_input, :].reshape(x.size(0), -1))
                else:
                    raise ValueError("Unsupported num_ch value")
            spk1, mem1 = self.lif1(out1, mem1)
            out2 = self.fc2(spk1)
            spk2, mem2 = self.lif2(out2, mem2)
            out_rec.append(spk2)
        
        return torch.stack(out_rec)

class SNN_test(nn.Module):
    def __init__(
        self,
        num_channel=1,
        num_input=24,
        num_hidden=[16, 2],
        beta=0.5,
        reset = 'none',
    ):
        super().__init__()
        self.num_channel = num_channel
        self.num_input = num_input
        self.fc1 = nn.Linear(num_channel*num_input, num_hidden[0])
        self.lif1 = snn.Leaky(beta=beta, learn_beta=False, reset_mechanism=reset)
        self.fc2 = nn.Linear(num_hidden[0], num_hidden[1])
        self.lif2 = snn.Leaky(beta=beta, learn_beta=False, reset_mechanism=reset)

    def forward(self, x):
        spk1_rec = []
        out_rec = []
        mem1 = self.lif1.reset_mem()
        mem2 = self.lif2.reset_mem()

        for step in tqdm(range(x.size(1)-self.num_input+1)):
            if self.num_input == 1:
                out1 = self.fc1(x[:,step])
            else:
                if self.num_channel == 1:
                    out1 = self.fc1(x[:,step:step+self.num_input, 0])
                elif self.num_channel == 2:
                    out1 = self.fc1(x[:,step:step+self.num_input, :].reshape(x.size(0), -1))
                else:
                    raise ValueError("Unsupported num_channel value")
            spk1, mem1 = self.lif1(out1, mem1)
            out2 = self.fc2(spk1)
            spk2, mem2 = self.lif2(out2, mem2)
            
            spk1_rec.append(spk1)
            out_rec.append(spk2)
    
        return torch.stack(out_rec), (torch.stack(spk1_rec))
    
