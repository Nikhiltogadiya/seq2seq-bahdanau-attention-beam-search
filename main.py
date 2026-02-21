import torch
import torch.nn as nn
import torch.optim as optim
import math
import time
import spacy
from datasets import load_dataset
import os

from data_loader import get_dataloaders
from model import Encoder, Attention, Decoder, Seq2Seq
from train import train_epoch, evaluate_epoch, init_weights
from inference import translate_sentence_greedy, translate_sentence_beam_search, display_attention, calculate_bleu

def epoch_time(start_time, end_time):
    elapsed_time = end_time - start_time
    elapsed_mins = int(elapsed_time / 60)
    elapsed_secs = int(elapsed_time - (elapsed_mins * 60))
    return elapsed_mins, elapsed_secs

if __name__ == '__main__':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Configuration
    BATCH_SIZE = 32
    NUM_EPOCHS = 10
    CLIP = 1
    
    # 1. Load Data
    print("Loading data and building vocabularies...")
    train_loader, valid_loader, test_loader, src_vocab, trg_vocab, pad_idx = get_dataloaders(BATCH_SIZE)
    
    INPUT_DIM = len(src_vocab)
    OUTPUT_DIM = len(trg_vocab)
    ENC_EMB_DIM = 256
    DEC_EMB_DIM = 256
    ENC_HID_DIM = 512
    DEC_HID_DIM = 512
    ENC_DROPOUT = 0.5
    DEC_DROPOUT = 0.5
    
    print(f"Source Vocab Size: {INPUT_DIM}")
    print(f"Target Vocab Size: {OUTPUT_DIM}")
    
    # 2. Build Model
    attn = Attention(ENC_HID_DIM, DEC_HID_DIM)
    enc = Encoder(INPUT_DIM, ENC_EMB_DIM, ENC_HID_DIM, DEC_HID_DIM, ENC_DROPOUT)
    dec = Decoder(OUTPUT_DIM, DEC_EMB_DIM, ENC_HID_DIM, DEC_HID_DIM, DEC_DROPOUT, attn)
    
    model = Seq2Seq(enc, dec, device).to(device)
    model.apply(init_weights)
    
    optimizer = optim.Adam(model.parameters())
    criterion = nn.CrossEntropyLoss(ignore_index=pad_idx)
    
    print(f'The model has {sum(p.numel() for p in model.parameters() if p.requires_grad):,} trainable parameters')
    
    best_valid_loss = float('inf')
    model_path = 'model.pt'
    
    if not os.path.exists(model_path):
        # 3. Training Loop
        print("Starting training...")
        for epoch in range(NUM_EPOCHS):
            start_time = time.time()
            
            train_loss = train_epoch(model, train_loader, optimizer, criterion, CLIP, device)
            valid_loss = evaluate_epoch(model, valid_loader, criterion, device)
            
            end_time = time.time()
            epoch_mins, epoch_secs = epoch_time(start_time, end_time)
            
            if valid_loss < best_valid_loss:
                best_valid_loss = valid_loss
                torch.save(model.state_dict(), model_path)
                
            print(f'Epoch: {epoch+1:02} | Time: {epoch_mins}m {epoch_secs}s')
            print(f'\tTrain Loss: {train_loss:.3f} | Train PPL: {math.exp(train_loss):7.3f}')
            print(f'\t Val. Loss: {valid_loss:.3f} |  Val. PPL: {math.exp(valid_loss):7.3f}')
    else:
        print("Found existing trained model checkpoint. Skipping training.")
        
    # 4. Load Best Model and Testing
    model.load_state_dict(torch.load(model_path, weights_only=True))
    test_loss = evaluate_epoch(model, test_loader, criterion, device)
    print(f'| Test Loss: {test_loss:.3f} | Test PPL: {math.exp(test_loss):7.3f} |')
    
    # 5. Inference and Visualization
    spacy_de = spacy.load('de_core_news_sm')
    dataset = load_dataset("bentrevett/multi30k")
    test_data = dataset['test']
    
    # Example 1
    example_idx = 10
    src_sentence = test_data[example_idx]['de']
    trg_sentence = test_data[example_idx]['en']
    print("\n--- Example 1 ---")
    print(f'Source string: {src_sentence}')
    print(f'Target string: {trg_sentence}')
    
    # Greedy Decoding
    translation_greedy, attention_greedy = translate_sentence_greedy(src_sentence, src_vocab, trg_vocab, spacy_de, model, device)
    print(f'Greedy predicted translation: {" ".join(translation_greedy)}')
    display_attention(src_sentence, translation_greedy, attention_greedy)
    
    # Beam Search Decoding
    translation_beam, attention_beam = translate_sentence_beam_search(src_sentence, src_vocab, trg_vocab, spacy_de, model, device, k=3)
    print(f'Beam Search predicted translation: {" ".join(translation_beam)}')
    display_attention(src_sentence, translation_beam, attention_beam)
    
    # 6. Evaluation
    test_data_subset = list(test_data)[:500]  # take first 500 for fast eval
    print("\nCalculating BLEU Score (Greedy)...")
    bleu_greedy = calculate_bleu(test_data_subset, src_vocab, trg_vocab, spacy_de, model, device, use_beam=False)
    print(f'BLEU score (Greedy) on test subset = {bleu_greedy*100:.2f}')
    
    print("\nCalculating BLEU Score (Beam Search)...")
    bleu_beam = calculate_bleu(test_data_subset, src_vocab, trg_vocab, spacy_de, model, device, use_beam=True, k=3)
    print(f'BLEU score (Beam Search) on test subset = {bleu_beam*100:.2f}')
