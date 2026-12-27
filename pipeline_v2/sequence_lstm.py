"""Optional actual sequence autoencoder, fit only on normal training blocks."""
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from pipeline_v2.run import events, calibrate, evaluate, SEED

def run_lstm(d,y,tr,va,te,vocab,fpr,out):
    torch.manual_seed(SEED);torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    rng=np.random.default_rng(SEED)
    enc={e:i+2 for i,e in enumerate(vocab)}
    max_len=128
    def tokens(idx):
        arr=np.zeros((len(idx),max_len),dtype=np.int64)
        for i,s in enumerate(d.Features.iloc[idx]):
            seq=events(s); seq=seq if len(seq)<=max_len else seq[:64]+seq[-64:]
            for j,e in enumerate(seq): arr[i,j]=enc.get(e,1)
        return torch.from_numpy(arr)
    class AE(nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding=nn.Embedding(len(enc)+2,24,padding_idx=0)
            self.encoder=nn.LSTM(24,32,batch_first=True)
            self.decoder=nn.LSTM(32,32,batch_first=True)
            self.head=nn.Linear(32,len(enc)+2)
        def forward(self,x):
            lengths=(x!=0).sum(1).clamp(min=1).cpu()
            embedded=self.embedding(x)
            packed=nn.utils.rnn.pack_padded_sequence(embedded,lengths,batch_first=True,enforce_sorted=False)
            _,(h,_)=self.encoder(packed)
            z=h[-1].unsqueeze(1).expand(-1,x.shape[1],-1).contiguous()
            o,_=self.decoder(z)
            return self.head(o)
    model=AE()
    opt=torch.optim.Adam(model.parameters(),lr=1e-3)
    loss_fn=nn.CrossEntropyLoss(ignore_index=0,reduction="none")
    train=tr[y[tr]==0]
    if len(train)>10000:train=rng.choice(train,10000,replace=False)
    loader=DataLoader(TensorDataset(tokens(train)),batch_size=128,shuffle=True)
    def per_example(x):
        logits=model(x)
        loss=loss_fn(logits.transpose(1,2),x)
        return loss.sum(1)/(x!=0).sum(1).clamp(min=1)
    history=[]
    for epoch in range(5):
        model.train(); total=0.0; count=0
        for (x,) in loader:
            opt.zero_grad();loss=per_example(x).mean();loss.backward();opt.step();total+=float(loss.detach())*len(x);count+=len(x)
        history.append(total/count)
        print(f"LSTM epoch {epoch+1}/5 loss={history[-1]:.6f}",flush=True)
    def scores(idx):
        model.eval();values=[]
        with torch.no_grad():
            for (x,) in DataLoader(TensorDataset(tokens(idx)),batch_size=256):
                values.append(per_example(x).numpy())
        return np.concatenate(values).astype(np.float64)
    v=scores(va);th=calibrate(v[y[va]==0],fpr);s=scores(te)
    torch.save({"state_dict":model.state_dict(),"vocabulary":vocab,"max_length":max_len,"threshold":th},out/"lstm_sequence.pt")
    return evaluate(y[te],s,th),s,v,history,len(train)
