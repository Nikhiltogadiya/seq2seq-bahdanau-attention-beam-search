import torch
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import nltk
from collections import deque

def translate_sentence_greedy(sentence, src_vocab, trg_vocab, src_tokenizer, model, device, max_len=50):
    model.eval()
    
    if isinstance(sentence, str):
        tokens = [tok.text.lower() for tok in src_tokenizer.tokenizer(sentence)]
    else:
        tokens = [tok.lower() for tok in sentence]

    tokens = ['<sos>'] + tokens + ['<eos>']
    src_indexes = [src_vocab[tok] for tok in tokens]
    
    src_tensor = torch.LongTensor(src_indexes).unsqueeze(1).to(device)
    
    with torch.no_grad():
        encoder_outputs, hidden = model.encoder(src_tensor)
        
    trg_indexes = [trg_vocab['<sos>']]
    attentions = torch.zeros(max_len, 1, len(src_indexes)).to(device)
    
    for i in range(max_len):
        trg_tensor = torch.LongTensor([trg_indexes[-1]]).to(device)
        
        with torch.no_grad():
            output, hidden, attention = model.decoder(trg_tensor, hidden, encoder_outputs)
            
        attentions[i] = attention
        pred_token = output.argmax(1).item()
        trg_indexes.append(pred_token)
        
        if pred_token == trg_vocab['<eos>']:
            break
            
    trg_tokens = [trg_vocab.itos[i] for i in trg_indexes]
    
    return trg_tokens[1:], attentions[:len(trg_tokens)-1]

class BeamNode:
    def __init__(self, prob, trg_indexes, hidden, attentions):
        self.prob = prob
        self.trg_indexes = trg_indexes
        self.hidden = hidden
        self.attentions = attentions
        
def translate_sentence_beam_search(sentence, src_vocab, trg_vocab, src_tokenizer, model, device, k=3, max_len=50):
    model.eval()
    
    if isinstance(sentence, str):
        tokens = [tok.text.lower() for tok in src_tokenizer.tokenizer(sentence)]
    else:
        tokens = [tok.lower() for tok in sentence]

    tokens = ['<sos>'] + tokens + ['<eos>']
    src_indexes = [src_vocab[tok] for tok in tokens]
    src_tensor = torch.LongTensor(src_indexes).unsqueeze(1).to(device)
    
    with torch.no_grad():
        encoder_outputs, hidden = model.encoder(src_tensor)
        
    # Start with <sos>
    nodes = [BeamNode(prob=0.0, trg_indexes=[trg_vocab['<sos>']], hidden=hidden, attentions=[])]
    
    completed = []
    
    for step in range(max_len):
        new_nodes = []
        
        for node in nodes:
            if node.trg_indexes[-1] == trg_vocab['<eos>']:
                completed.append(node)
                continue
                
            trg_tensor = torch.LongTensor([node.trg_indexes[-1]]).to(device)
            
            with torch.no_grad():
                output, next_hidden, attention = model.decoder(trg_tensor, node.hidden, encoder_outputs)
            
            # log soft max for stable probabilities addition
            log_probs = torch.nn.functional.log_softmax(output, dim=1).squeeze(0)
            
            topk_probs, topk_indices = log_probs.topk(k)
            
            for i in range(k):
                next_prob = node.prob + topk_probs[i].item()
                next_index = topk_indices[i].item()
                
                new_node = BeamNode(
                    prob=next_prob, 
                    trg_indexes=node.trg_indexes + [next_index], 
                    hidden=next_hidden, 
                    attentions=node.attentions + [attention]
                )
                new_nodes.append(new_node)
                
        # Handle case where all nodes hit EOS
        if len(new_nodes) == 0:
            break
            
        # Sort and prune to top k
        new_nodes = sorted(new_nodes, key=lambda n: n.prob, reverse=True)[:k]
        nodes = new_nodes
        
    if len(completed) == 0:
        completed = nodes
        
    best_hypothesis = sorted(completed, key=lambda n: n.prob, reverse=True)[0]
    
    trg_tokens = [trg_vocab.itos[i] for i in best_hypothesis.trg_indexes]
    
    # Check if attentions list is empty before stacking
    if len(best_hypothesis.attentions) > 0:
        attentions_tensor = torch.stack(best_hypothesis.attentions)
    else:
        attentions_tensor = torch.zeros(1, 1, 1).to(device) # dummy fallback
        
    return trg_tokens[1:], attentions_tensor

def calculate_bleu(dataset, src_vocab, trg_vocab, src_tokenizer, model, device, max_len=50, use_beam=False, k=3):
    trgs = []
    pred_trgs = []
    
    import spacy
    en_tokenizer = spacy.load('en_core_web_sm').tokenizer
    
    for item in dataset:
        src = item['de']
        trg = item['en']
        
        if use_beam:
            pred_trg, _ = translate_sentence_beam_search(src, src_vocab, trg_vocab, src_tokenizer, model, device, k=k, max_len=max_len)
        else:
            pred_trg, _ = translate_sentence_greedy(src, src_vocab, trg_vocab, src_tokenizer, model, device, max_len=max_len)
            
        # Remove <eos> token for bleu
        if len(pred_trg) > 0 and pred_trg[-1] == trg_vocab.itos[trg_vocab['<eos>']]:
            pred_trg = pred_trg[:-1]
            
        trg_tokens = [tok.text.lower() for tok in en_tokenizer(trg)]
        
        pred_trgs.append(pred_trg)
        trgs.append([trg_tokens])
        
    return nltk.translate.bleu_score.corpus_bleu(trgs, pred_trgs)

def display_attention(sentence, translation, attention, save_path=None):
    fig = plt.figure(figsize=(10,10))
    ax = fig.add_subplot(111)
    
    attention = attention.squeeze(1).cpu().detach().numpy()
    
    cax = ax.matshow(attention, cmap='bone')
    
    ax.tick_params(labelsize=15)
    
    if isinstance(sentence, str):
        import spacy
        de_tokenizer = spacy.load('de_core_news_sm').tokenizer
        x_ticks = [''] + ['<sos>'] + [t.text.lower() for t in de_tokenizer(sentence)] + ['<eos>']
    else:
        x_ticks = [''] + ['<sos>'] + [t.lower() for t in sentence] + ['<eos>']
        
    y_ticks = [''] + translation
    
    # Avoid UserWarning by setting ticks explicitly
    ax.set_xticks(np.arange(len(x_ticks)))
    ax.set_yticks(np.arange(len(y_ticks)))
    
    ax.set_xticklabels(x_ticks, rotation=45)
    ax.set_yticklabels(y_ticks)
    
    ax.xaxis.set_major_locator(ticker.MultipleLocator(1))
    ax.yaxis.set_major_locator(ticker.MultipleLocator(1))
    
    if save_path:
        plt.savefig(save_path)
    plt.close(fig)
