"""
Check distinctiveness of BioBERT embeddings for anatomical label
descriptions (Left/Right white matter, thalamus, caudate).

• Requires PyTorch ≥ 2.2  OR  transformers ≤ 4.38.x
  (see README in earlier message for the version‑compat fix)
"""

# ---------------------------------------------------------------------
# 0. Install dependencies  (uncomment the next two lines the first time)
# ---------------------------------------------------------------------
# !pip install --upgrade torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
# !pip install "transformers>=4.38,<4.39" pandas matplotlib

import torch
import pandas as pd
import matplotlib.pyplot as plt
from transformers import AutoTokenizer, AutoModel

EMBED_DIM = 300
TEXT_DIM = 300
SEQ_LEN = 10

def embed_text_batch(text_list, ft_model, seq_len=SEQ_LEN, embed_dim=EMBED_DIM):
    """
    Args:
        text_list: List[str], e.g., ['cine_mri']
    Returns:
        Tensor of shape [B, SEQ_LEN, EMBED_DIM]
    """
    batch_embeddings = []

    for text in text_list:
        tokens = text.lower().split()[:seq_len]  # Basic tokenizer
        vecs = []

        for tok in tokens:
            if tok in ft_model.wv:
                vecs.append(torch.tensor(ft_model.wv[tok]))
            else:
                vecs.append(torch.zeros(embed_dim))  # OOV

        # Pad to seq_len
        while len(vecs) < seq_len:
            vecs.append(torch.zeros(embed_dim))

        vec_tensor = torch.stack(vecs)  # [SEQ_LEN, EMBED_DIM]
        batch_embeddings.append(vec_tensor)

    return torch.stack(batch_embeddings)  # [B, SEQ_LEN, EMBED_DIM]

# ---------------------------------------------------------------------
# 1.  Device setup
# ---------------------------------------------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# ---------------------------------------------------------------------
# 2.  Load BioBERT (weights ~420 MB, downloads once then cached)
# ---------------------------------------------------------------------
MODEL_NAME = "dmis-lab/biobert-base-cased-v1.1"

tokenizer  = AutoTokenizer.from_pretrained(MODEL_NAME)
bert_model = AutoModel.from_pretrained(MODEL_NAME).to(device)
bert_model.eval()
for p in bert_model.parameters():        # keep BioBERT frozen
    p.requires_grad = False

HIDDEN = bert_model.config.hidden_size   # 768

# ---------------------------------------------------------------------
# 3.  Helper: embed a batch of texts  →  [B, SEQ_LEN, 768]
# ---------------------------------------------------------------------
@torch.no_grad()
def embed_text_batch(text_list, seq_len=25):
    enc = tokenizer(
        text_list,
        padding="max_length",
        truncation=True,
        max_length=seq_len,
        return_tensors="pt"
    )
    input_ids      = enc["input_ids"     ].to(device)
    attention_mask = enc["attention_mask"].to(device)

    out = bert_model(input_ids=input_ids, attention_mask=attention_mask)
    return out.last_hidden_state         # [B, SEQ_LEN, 768]

# ---------------------------------------------------------------------
# 4.  Rich label descriptions
# # ---------------------------------------------------------------------
# label_text = {
#     1 : "Left‑hemisphere cerebral white‑matter tracts—densely myelinated axonal bundles that interconnect frontal, parietal, temporal and occipital cortices on the left side of the brain.",
#     7 : "Left thalamus—deep gray‑matter relay hub in the diencephalon that gates and integrates sensory and motor signals before they reach the left cerebral cortex.",
#     8 : "Left caudate nucleus—the curved, C‑shaped dorsal striatal gray‑matter structure involved in motor planning, procedural learning and reward processing in the left hemisphere.",
#     20: "Right‑hemisphere cerebral white‑matter tracts—myelinated super‑highways linking cortical and subcortical regions across the right side, enabling rapid long‑range neural communication.",
#     26: "Right thalamus—sensory‑motor relay station of the right diencephalon that filters ascending information and modulates cortical arousal for the right cerebral cortex.",
#     27: "Right caudate nucleus—the arcing dorsal striatal gray‑matter body on the right side, critical for habit formation, movement regulation and goal‑directed action selection."
# }
# label_text = {
#     1: "Left-Cerebral-White-Matter, not Right-Cerebral-White-Matter",
#     7: "Left-Thalamus, not Right-Thalamus",
#     8: "Left-Caudate, not Right-Caudate",
#     20: "Right-Cerebral-White-Matter, not Left-Cerebral-White-Matter",
#     26: "Right-Thalamus, not Left-Thalamus",
#     27: "Right-Caudate, not Left-Caudate"
# }

label_text = {
    1 : "«LWMα» Medulla alba sinistra: left‑side commissural and association fibers enabling corticocortical signaling.",
    20: "«LWMω» Medulla alba dextra: right‑hemisphere projection highways mediating interlobar exchange.",
    7 : "«THLβ» Thalamus sinister: diencephalic relay regulating sensory influx to the left neocortex.",
    26: "«THLδ» Thalamus dexter: right relay complex modulating cortical arousal rhythms.",
    8 : "deb",
    27: "rishov"
}


# ---------------------------------------------------------------------
# 5.  Compute embeddings (CLS token) and cosine similarity
# ---------------------------------------------------------------------
texts = list(label_text.values())
token_emb = embed_text_batch(texts)          # [6, SEQ_LEN, 768]
vecs      = token_emb[:, 0, :]               # CLS embedding  [6, 768]

vecs = vecs / vecs.norm(dim=1, keepdim=True) # L2‑normalize
sim  = torch.matmul(vecs, vecs.T).cpu().numpy()

ids = list(label_text.keys())
df  = pd.DataFrame(sim, index=ids, columns=ids)

print("\nCosine similarity matrix (CLS embeddings):\n")
print(df.round(3))

# ---------------------------------------------------------------------
# 6.  Heat‑map for quick visual inspection
# ---------------------------------------------------------------------
plt.figure(figsize=(6,5))
plt.imshow(sim, vmin=-1, vmax=1, cmap="coolwarm")
plt.xticks(range(len(ids)), ids, rotation=45)
plt.yticks(range(len(ids)), ids)
plt.colorbar(label="cosine similarity")
plt.title("BioBERT embedding similarity of label descriptions")
plt.tight_layout()
plt.show()
plt.savefig("label_embedding_similarity.png", dpi=300)   # ← **save the figure**
print("Plot saved as label_embedding_similarity.png")    # ← **status message**
