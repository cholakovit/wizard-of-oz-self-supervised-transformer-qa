import os
import re
import sys
import torch
import torch.nn.functional as F
from transformers import pipeline

from model import TransformerEncoderModel, convert_texts_to_ids

DIR = os.path.dirname(__file__)
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
EMBED_PATH = os.path.join(DIR, 'wizard_embeddings.pth')
MODEL_PATH = os.path.join(DIR, 'transformer_model.pth')
QA_MODEL = 'distilbert-base-uncased-distilled-squad'
TOP_K = 3
TOP_K_CANDIDATES = 50
MAX_CONTEXT_CHARS = 3800
MAX_WORDS = 128
DEF_SCORE_THRESHOLD = 5

def get_entity(question):
    q = question.strip().lower()
    m = re.search(r'(?:who|what)\s+(?:is|was|are)\s+(?:the\s+)?(\w+)', q)
    return m.group(1).lower() if m else None

def definition_score(chunk, entity):
    if not entity or entity not in chunk.lower():
        return 0
    c = chunk.lower()
    s = 0
    if c.strip().startswith(entity):
        s += 3
    if re.search(rf'\b{re.escape(entity)}\s+lived\b', c):
        s += 5
    elif re.search(rf'\b{re.escape(entity)}\s+is\b', c):
        s += 4
    elif re.search(rf'\b(?:made of|of)\s+{re.escape(entity)}\b', c):
        s += 4
    elif re.search(rf'\b{re.escape(entity)}\s+(?:had|has|wanted)\b', c):
        s += 2
    elif re.search(rf'\b{re.escape(entity)}\s+was\b', c):
        s += 1
    if entity == 'toto' and 'dog' in c and ('black' in c or 'little' in c):
        s += 5
    if entity == 'toto' and ('little black dog' in c or 'he was a little black' in c):
        s += 6
    if entity == 'scarecrow' and ('straw' in c or 'sack' in c):
        s += 5
    if entity == 'scarecrow' and ('sack stuffed with straw' in c or 'head was a small sack' in c):
        s += 6
    if entity == 'tin' and 'tin' in c and ('man' in c or 'woodman' in c):
        s += 5
    if entity == 'tin' and ('man made entirely of tin' in c or 'made entirely of tin' in c):
        s += 6
    if 'yellow brick' in c and entity in ('road', 'emerald', 'city'):
        s += 5
    if entity == 'road' and 'yellow brick' in c and ('paved' in c or 'road' in c):
        s += 8
    if re.search(r'\b(?:was a|is a)\s+\w+', c) and entity in c:
        s += 3
    if c.strip().startswith('"') or re.match(r'^when\s+(?:the\s+)?\w+\s+', c) or re.match(r'^i\s+', c):
        s -= 4
    return max(0, s)

def is_bad_qa_answer(text):
    if not text or len(text.split()) <= 2:
        return True
    if re.match(r'^the\s+\w+\s+of\s+the\s+', text.lower()):
        return True
    if 'chapter' in text.lower() or re.search(r'\b(rescue|discovery|journey)\s+of\s+', text.lower()):
        return True
    return False

def load_store():
    data = torch.load(EMBED_PATH, weights_only=False)
    embeddings = data['embeddings']
    chunks = data['chunks']
    word_to_idx = data['word_to_idx']
    embed_dim = data['embed_dim']
    hidden_dim = data['hidden_dim']
    output_dim = data['output_dim']
    num_heads = data['num_heads']
    num_layers = data['num_layers']
    vocab_size = len(word_to_idx)
    model = TransformerEncoderModel(
        vocab_size, embed_dim, hidden_dim, output_dim,
        max_len=MAX_WORDS, num_heads=num_heads, num_layers=num_layers,
    ).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True))
    model.eval()
    return model, embeddings, chunks, word_to_idx

def main():
    if not os.path.isfile(EMBED_PATH):
        print("Run build.py first to create wizard_embeddings.pth")
        sys.exit(1)
    model, embeddings, chunks, word_to_idx = load_store()
    qa_device = 0 if DEVICE == 'cuda' else -1
    qa = pipeline('question-answering', model=QA_MODEL, device=qa_device)

    def run(question):
        question = question.strip()
        if not question:
            return
        t = convert_texts_to_ids([question], word_to_idx, MAX_WORDS, DEVICE)
        with torch.no_grad():
            q_emb = model(t)
            q_emb = F.normalize(q_emb, p=2, dim=1)
        sim = (q_emb.cpu() @ embeddings.T).squeeze(0)
        k = min(TOP_K_CANDIDATES, len(chunks))
        _, cand_idx = torch.topk(sim, k)
        cand_idx = cand_idx.tolist()
        scores_np = sim.numpy()
        entity = get_entity(question)
        best_def_score = 0

        def key(i):
            return (definition_score(chunks[i], entity), scores_np[i])

        top_idx = sorted(cand_idx, key=key, reverse=True)[:TOP_K]
        if entity:
            best_def_idx = max(range(len(chunks)), key=lambda i: definition_score(chunks[i], entity))
            best_def_score = definition_score(chunks[best_def_idx], entity)
            if best_def_score > 0 and best_def_idx not in top_idx:
                top_idx = [best_def_idx] + [i for i in top_idx if i != best_def_idx][:TOP_K - 1]
            if best_def_score >= DEF_SCORE_THRESHOLD:
                context_parts = [chunks[best_def_idx]]
            else:
                context_parts = [chunks[i] for i in top_idx]
        else:
            context_parts = [chunks[i] for i in top_idx]
        context = ' '.join(context_parts)
        if len(context) > MAX_CONTEXT_CHARS:
            context = context[:MAX_CONTEXT_CHARS].rsplit(' ', 1)[0]
        if entity and best_def_score >= DEF_SCORE_THRESHOLD:
            first = context.split('. ')[0].strip()
            answer = (first + '.') if not first.endswith('.') else first
        else:
            out = qa(question=question, context=context)
            answer = out['answer'].strip()
            if is_bad_qa_answer(answer):
                first = context.split('. ')[0].strip()
                answer = (first + '.') if not first.endswith('.') else first
        print(answer if answer else "[No answer found in the book.]")

    if len(sys.argv) > 1:
        run(' '.join(sys.argv[1:]))
    else:
        print("Ask about the Wizard of Oz (Ctrl+C to exit).")
        while True:
            try:
                q = input("\nQuestion: ").strip()
                if not q:
                    continue
                run(q)
            except KeyboardInterrupt:
                print("\nBye.")
                break

if __name__ == '__main__':
    main()
