import spacy
import torch
from torch.utils.data import Dataset, DataLoader
from collections import Counter
from datasets import load_dataset
from torch.nn.utils.rnn import pad_sequence

class Vocab:
    def __init__(self, freqs, min_freq=2):
        self.itos = ['<unk>', '<pad>', '<sos>', '<eos>']
        self.stoi = {tok: i for i, tok in enumerate(self.itos)}
        
        for tok, freq in freqs.items():
            if freq >= min_freq:
                self.stoi[tok] = len(self.itos)
                self.itos.append(tok)
                
    def __len__(self):
        return len(self.itos)
        
    def __getitem__(self, token):
        return self.stoi.get(token, self.stoi['<unk>'])

class Multi30kDataset(Dataset):
    def __init__(self, hf_dataset, src_vocab, trg_vocab, src_tokenizer, trg_tokenizer):
        self.dataset = hf_dataset
        self.src_vocab = src_vocab
        self.trg_vocab = trg_vocab
        self.src_tokenizer = src_tokenizer
        self.trg_tokenizer = trg_tokenizer

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        src_text = self.dataset[idx]['de']
        trg_text = self.dataset[idx]['en']
        
        src_tokens = [tok.text.lower() for tok in self.src_tokenizer.tokenizer(src_text)]
        trg_tokens = [tok.text.lower() for tok in self.trg_tokenizer.tokenizer(trg_text)]
        
        src_indices = [self.src_vocab['<sos>']] + [self.src_vocab[tok] for tok in src_tokens] + [self.src_vocab['<eos>']]
        trg_indices = [self.trg_vocab['<sos>']] + [self.trg_vocab[tok] for tok in trg_tokens] + [self.trg_vocab['<eos>']]
        
        return torch.tensor(src_indices), torch.tensor(trg_indices)

def collate_fn(batch, pad_idx):
    src_batch, trg_batch = [], []
    for src_item, trg_item in batch:
        src_batch.append(src_item)
        trg_batch.append(trg_item)
        
    src_batch = pad_sequence(src_batch, padding_value=pad_idx, batch_first=False)
    trg_batch = pad_sequence(trg_batch, padding_value=pad_idx, batch_first=False)
    
    return src_batch, trg_batch

def build_vocab(dataset, tokenizer, lang):
    freqs = Counter()
    for item in dataset:
        tokens = [tok.text.lower() for tok in tokenizer.tokenizer(item[lang])]
        freqs.update(tokens)
    return Vocab(freqs)

def get_dataloaders(batch_size=128):
    spacy_de = spacy.load('de_core_news_sm')
    spacy_en = spacy.load('en_core_web_sm')
    
    dataset = load_dataset("bentrevett/multi30k")
    train_data = dataset['train']
    valid_data = dataset['validation']
    test_data = dataset['test']
    
    src_vocab = build_vocab(train_data, spacy_de, 'de')
    trg_vocab = build_vocab(train_data, spacy_en, 'en')
    
    pad_idx = src_vocab['<pad>']
    
    # Create dataset objects
    train_dataset = Multi30kDataset(train_data, src_vocab, trg_vocab, spacy_de, spacy_en)
    valid_dataset = Multi30kDataset(valid_data, src_vocab, trg_vocab, spacy_de, spacy_en)
    test_dataset = Multi30kDataset(test_data, src_vocab, trg_vocab, spacy_de, spacy_en)
    
    # Create dataloaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, 
                              collate_fn=lambda x: collate_fn(x, pad_idx))
    valid_loader = DataLoader(valid_dataset, batch_size=batch_size, shuffle=False, 
                              collate_fn=lambda x: collate_fn(x, pad_idx))
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, 
                             collate_fn=lambda x: collate_fn(x, pad_idx))
                             
    return train_loader, valid_loader, test_loader, src_vocab, trg_vocab, pad_idx
