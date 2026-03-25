import os
import re
import torch
import torch.nn.functional as F

from model import TransformerEncoderModel, build_vocab, convert_texts_to_ids

BOOK_PATH = os.path.join(os.path.dirname(__file__), 'wizard_of_oz.txt')
OUT_PATH = os.path.join(os.path.dirname(__file__), 'wizard_embeddings.pth')
MODEL_PATH = os.path.join(os.path.dirname(__file__), 'transformer_model.pth')
VOCAB_PATH = os.path.join(os.path.dirname(__file__), 'transformer_vocab.pth')
MAX_CHUNK_CHARS = 350
EMBED_DIM = 64
HIDDEN_DIM = 128
OUTPUT_DIM = 64
MAX_WORDS = 128
NUM_HEADS = 2
NUM_LAYERS = 2
CONTRASTIVE_EPOCHS = 20
NUM_NEGATIVES = 4
BATCH_SIZE = 16
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

def make_chunks(text, max_len=MAX_CHUNK_CHARS):
    chunks = []
    for block in re.split(r'\n\s*\n', text):
        block = block.strip()
        if not block:
            continue
        if len(block) <= max_len:
            chunks.append(block)
        else:
            start = 0
            while start < len(block):
                end = min(start + max_len, len(block))
                slice_text = block[start:end]
                if end < len(block):
                    last_space = slice_text.rfind(' ')
                    if last_space > max_len // 2:
                        end = start + last_space + 1
                        slice_text = block[start:end]
                chunks.append(slice_text)
                start = end
    return chunks

def main():
    with open(BOOK_PATH, 'r', encoding='utf-8') as f:
        book_text = f.read()
    chunks = make_chunks(book_text)
    word_to_idx, idx_to_word = build_vocab(chunks)
    vocab_size = len(word_to_idx)

    model = TransformerEncoderModel(
        vocab_size, EMBED_DIM, HIDDEN_DIM, OUTPUT_DIM,
        max_len=MAX_WORDS, num_heads=NUM_HEADS, num_layers=NUM_LAYERS,
    ).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4)

    for epoch in range(CONTRASTIVE_EPOCHS):
        model.train()
        total_loss = 0
        count = 0
        perm = torch.randperm(len(chunks), device=DEVICE)
        for start in range(0, len(chunks), BATCH_SIZE):
            batch_idx = perm[start:start + BATCH_SIZE]
            if len(batch_idx) == 0:
                continue
            batch_chunks = [chunks[i] for i in batch_idx.tolist()]
            query_ids = convert_texts_to_ids(batch_chunks, word_to_idx, MAX_WORDS, DEVICE)
            pos_ids = query_ids
            neg_indices = torch.randint(0, len(chunks), (len(batch_idx), NUM_NEGATIVES), device=DEVICE)
            neg_chunks = [[chunks[neg_indices[b, n].item()] for n in range(NUM_NEGATIVES)] for b in range(len(batch_idx))]
            flat_neg = [c for row in neg_chunks for c in row]
            neg_ids = convert_texts_to_ids(flat_neg, word_to_idx, MAX_WORDS, DEVICE)

            q_emb = model(query_ids)
            pos_emb = model(pos_ids)
            neg_emb = model(neg_ids)
            q_emb = F.normalize(q_emb, p=2, dim=1)
            pos_emb = F.normalize(pos_emb, p=2, dim=1)
            neg_emb = F.normalize(neg_emb, p=2, dim=1)

            sim_pos = (q_emb * pos_emb).sum(1, keepdim=True)
            neg_emb = neg_emb.view(len(batch_idx), NUM_NEGATIVES, -1)
            sim_neg = torch.bmm(q_emb.unsqueeze(1), neg_emb.transpose(1, 2)).squeeze(1)
            logits = torch.cat([sim_pos, sim_neg], dim=1)
            targets = torch.zeros(len(batch_idx), dtype=torch.long, device=DEVICE)
            loss = F.cross_entropy(logits, targets)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            count += 1
        print(f"Epoch {epoch + 1}/{CONTRASTIVE_EPOCHS}, loss: {total_loss / max(count, 1):.4f}")

    model.eval()
    embeddings_list = []
    with torch.no_grad():
        for i in range(0, len(chunks), BATCH_SIZE):
            batch = chunks[i:i + BATCH_SIZE]
            t = convert_texts_to_ids(batch, word_to_idx, MAX_WORDS, DEVICE)
            emb = model(t)
            emb = F.normalize(emb, p=2, dim=1)
            embeddings_list.append(emb.cpu())
    embeddings = torch.cat(embeddings_list, dim=0)

    out_dir = os.path.dirname(__file__)
    torch.save({
        'embeddings': embeddings,
        'chunks': chunks,
        'word_to_idx': word_to_idx,
        'idx_to_word': idx_to_word,
        'output_dim': OUTPUT_DIM,
        'embed_dim': EMBED_DIM,
        'hidden_dim': HIDDEN_DIM,
        'num_heads': NUM_HEADS,
        'num_layers': NUM_LAYERS,
    }, OUT_PATH)
    torch.save(model.state_dict(), MODEL_PATH)
    torch.save({'word_to_idx': word_to_idx, 'idx_to_word': idx_to_word, 'vocab_size': vocab_size}, VOCAB_PATH)
    print(f"Saved {len(chunks)} chunks to {OUT_PATH}, {MODEL_PATH}, {VOCAB_PATH}")

if __name__ == '__main__':
    main()
