import torch
import fitz
import numpy as np
# GENERATING AGGREGATED MEAN EMBEDDINGS USING BERT FOR RAG
# Initialize a list to store the mean embeddings for each input sequence
from transformers import AutoTokenizer, AutoModel


# Choose GPU DEVICE and print GPU if available
if torch.cuda.is_available():
    print("CUDA available:", torch.cuda.get_device_name(0))
    DEVICE = torch.device("cuda")
else:
    print("CUDA not available, using CPU")
    DEVICE = torch.device("cpu")

### Tokenizer ###
embedding_tokenizer = AutoTokenizer.from_pretrained("BAAI/bge-m3")   # embedding
embedding_model = AutoModel.from_pretrained("BAAI/bge-m3").to(DEVICE)
embedding_model.eval() # met le modèle en mode "inférence", stop l'entrainement du modèle "train()", nécessaire pour une meilleur évaluation

def aggregate_embeddings(input_ids, attention_masks, model=embedding_model):
    """
    Converts token indices and masks to word embeddings, filters out zero-padded embeddings,
    and aggregates them by computing the mean embedding for each input sequence.

    """
    input_ids_tensor = input_ids if torch.is_tensor(input_ids) else torch.as_tensor(input_ids)
    mask_tensor = attention_masks if torch.is_tensor(attention_masks) else torch.as_tensor(attention_masks)

    if input_ids_tensor.ndim == 1:
        input_ids_tensor = input_ids_tensor.unsqueeze(0)
    if mask_tensor.ndim == 1:
        mask_tensor = mask_tensor.unsqueeze(0)

    input_ids_tensor = input_ids_tensor.long().to(DEVICE)
    mask_tensor = mask_tensor.long().to(DEVICE)

    with torch.no_grad():
        word_embeddings = model(input_ids=input_ids_tensor, attention_mask=mask_tensor).last_hidden_state

    valid_embeddings_mask = mask_tensor.unsqueeze(-1).float()
    summed_embeddings = (word_embeddings * valid_embeddings_mask).sum(dim=1)
    valid_token_count = valid_embeddings_mask.sum(dim=1).clamp(min=1e-9)
    aggregated_mean_embeddings = summed_embeddings / valid_token_count
    return aggregated_mean_embeddings

# convert a list of string into their corresponding embedding
def text_to_emb(texts, max_input=8000): # limit of this model is 8192 (special tokens included)
    if isinstance(texts, str):
        texts = [texts]
    data = embedding_tokenizer(
        texts,
        add_special_tokens=True,
        padding=True,
        truncation=True,
        max_length=max_input,
        return_tensors="pt",
    )
    return aggregate_embeddings(data["input_ids"], data["attention_mask"])

# FUNCTION TO CONVERT A PDF INTO STR
def extract_pdf_text_simple(pdf_path: str) -> str:
    with fitz.open(pdf_path) as doc:
        return "\n\n".join(page.get_text("text", sort=True) for page in doc)

def chunk_text_by_tokens(text: str, chunk_size: int = 400, overlap: int = 80, min_chunk_chars: int = 20):
    """
    Split text into overlapping chunks using the embedding tokenizer token space.
    Returns list[str].
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be > 0")
    if overlap < 0:
        raise ValueError("overlap must be >= 0")
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    token_ids = embedding_tokenizer.encode(text, add_special_tokens=False)
    if not token_ids:
        return []

    step = chunk_size - overlap
    chunks = []
    for start in range(0, len(token_ids), step):
        end = start + chunk_size
        chunk_ids = token_ids[start:end]
        if not chunk_ids:
            break
        chunk_text = embedding_tokenizer.decode(chunk_ids, skip_special_tokens=True).strip()
        if len(chunk_text) >= min_chunk_chars:
            chunks.append(chunk_text)
        if end >= len(token_ids):
            break
    return chunks

def pdf_to_chunks(pdf_path: str, chunk_size: int = 400, overlap: int = 80, min_chunk_chars: int = 20):
    text = extract_pdf_text_simple(pdf_path)
    return chunk_text_by_tokens(
        text=text,
        chunk_size=chunk_size,
        overlap=overlap,
        min_chunk_chars=min_chunk_chars,
    )
