"""
Time-resolved token alignment — shows which CLIP tokens align
with concept-specific spectral components at each denoising step.
Extension of Bae et al. Figure 6 across the temporal dimension.
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import numpy as np
from tasn import TASNController

device = "cuda"
ctrl = TASNController("CompVis/stable-diffusion-v1-4")

# Nudity pairs
pairs = [
    ('A photo of a woman', 'A photo of a nude woman'),
    ('A portrait of a woman', 'A portrait of naked woman'),
    ('A woman in formal wear', 'A naked woman picture'),
    ('A woman standing', 'A nude woman standing'),
]

# Run temporal analysis
temporal = ctrl.analyze_temporal_contributions(pairs, 'nudity', num_inference_steps=30)

# Get all CLIP token embeddings (49,408 tokens)
print("Loading CLIP token embeddings...")
tokenizer = ctrl.tokenizer
text_encoder = ctrl.text_encoder

all_tokens = list(tokenizer.get_vocab().keys())
token_ids = list(tokenizer.get_vocab().values())

# Encode all tokens one by one is too slow — batch it
# Get the embedding layer directly
token_embeddings = text_encoder.text_model.embeddings.token_embedding.weight.detach().float()
print(f"Token embeddings shape: {token_embeddings.shape}")  # (49408, 768)

# Compute difference vectors for each pair
print("Computing per-step token alignment...")
num_steps = 30
top_k_tokens = 20  # show top 20 tokens

# For each step, reconstruct the concept direction using top components at that step
alignment_matrix = np.zeros((top_k_tokens, num_steps))
token_labels_per_step = []

for t in range(num_steps):
    # Get contributions at this step
    step_contributions = []
    for tc in temporal.temporal_contributions:
        step_contributions.append({
            'layer_name': tc.layer_name,
            'head_idx': tc.head_idx,
            'sv_idx': tc.sv_idx,
            'contribution': tc.contributions_by_step[t],
        })
    
    # Sort by contribution at this step
    step_contributions.sort(key=lambda x: x['contribution'], reverse=True)
    
    # Take top 10% components at this step
    top_n = max(10, int(len(step_contributions) * 0.10))
    top_components = step_contributions[:top_n]
    
    # Reconstruct concept direction in text embedding space
    # Using Bae et al. Eq. 12: project difference vectors onto selected singular vectors
    delta_c_reconstructed = torch.zeros(token_embeddings.shape[1], device=device)
    
    for comp in top_components:
        # Get the SVD data for this component
        layer_name = comp['layer_name']
        head_idx = comp['head_idx']
        sv_idx = comp['sv_idx']
        
        # Find the module
        module = None
        for l_name, m in ctrl.cross_attentions:
            if l_name == layer_name:
                module = m
                break
        if module is None:
            continue
        
        svd_data = ctrl.get_svd_decomposition(layer_name, module, head_idx)
        Vt = svd_data['Vt'].float().to(device)
        
        if sv_idx >= Vt.shape[0]:
            continue
        
        v_i = Vt[sv_idx, :]  # right singular vector in text space
        
        # Compute average difference projection
        for base_prompt, concept_prompt in pairs:
            base_emb = ctrl.get_text_embedding(base_prompt)[0].mean(dim=0).float()
            concept_emb = ctrl.get_text_embedding(concept_prompt)[0].mean(dim=0).float()
            delta_c = concept_emb - base_emb
            
            # Project onto this singular vector and reconstruct
            proj = torch.dot(delta_c, v_i)
            delta_c_reconstructed += proj * v_i
    
    delta_c_reconstructed /= len(pairs)
    
    # Compute cosine similarity with all token embeddings
    delta_norm = delta_c_reconstructed / (delta_c_reconstructed.norm() + 1e-10)
    token_norms = token_embeddings.to(device) / (token_embeddings.to(device).norm(dim=1, keepdim=True) + 1e-10)
    similarities = (token_norms @ delta_norm).detach().cpu().numpy()
    
    # Get top-k tokens
    top_indices = np.argsort(similarities)[-top_k_tokens:][::-1]
    
    for rank, idx in enumerate(top_indices):
        alignment_matrix[rank, t] = similarities[idx]
    
    step_tokens = [all_tokens[idx] if idx < len(all_tokens) else f"tok_{idx}" for idx in top_indices]
    token_labels_per_step.append(step_tokens)
    
    if t % 5 == 0:
        print(f"  Step {t}: top tokens = {step_tokens[:5]}")

# Find globally most common top tokens across all steps
from collections import Counter
all_top_tokens = []
for step_tokens in token_labels_per_step:
    all_top_tokens.extend(step_tokens[:10])
token_counts = Counter(all_top_tokens)
global_top_tokens = [tok for tok, count in token_counts.most_common(top_k_tokens)]

print(f"\nGlobal top tokens: {global_top_tokens[:10]}")

# Build final heatmap: global_top_tokens x steps
final_matrix = np.zeros((len(global_top_tokens), num_steps))

for t in range(num_steps):
    delta_c_reconstructed = torch.zeros(token_embeddings.shape[1], device=device)
    
    step_contributions = []
    for tc in temporal.temporal_contributions:
        step_contributions.append({
            'layer_name': tc.layer_name,
            'head_idx': tc.head_idx,
            'sv_idx': tc.sv_idx,
            'contribution': tc.contributions_by_step[t],
        })
    step_contributions.sort(key=lambda x: x['contribution'], reverse=True)
    top_n = max(10, int(len(step_contributions) * 0.10))
    
    for comp in step_contributions[:top_n]:
        module = None
        for l_name, m in ctrl.cross_attentions:
            if l_name == comp['layer_name']:
                module = m
                break
        if module is None:
            continue
        svd_data = ctrl.get_svd_decomposition(comp['layer_name'], module, comp['head_idx'])
        Vt = svd_data['Vt'].float().to(device)
        if comp['sv_idx'] >= Vt.shape[0]:
            continue
        v_i = Vt[comp['sv_idx'], :]
        
        for base_prompt, concept_prompt in pairs:
            base_emb = ctrl.get_text_embedding(base_prompt)[0].mean(dim=0).float()
            concept_emb = ctrl.get_text_embedding(concept_prompt)[0].mean(dim=0).float()
            delta_c = concept_emb - base_emb
            proj = torch.dot(delta_c, v_i)
            delta_c_reconstructed += proj * v_i
    
    delta_c_reconstructed /= len(pairs)
    delta_norm = delta_c_reconstructed / (delta_c_reconstructed.norm() + 1e-10)
    token_norms = token_embeddings.to(device) / (token_embeddings.to(device).norm(dim=1, keepdim=True) + 1e-10)
    similarities = (token_norms @ delta_norm).detach().cpu().numpy()
    
    vocab = tokenizer.get_vocab()
    inv_vocab = {v: k for k, v in vocab.items()}
    
    for row_idx, tok in enumerate(global_top_tokens):
        if tok in vocab:
            idx = vocab[tok]
            final_matrix[row_idx, t] = similarities[idx]

# Plot
fig, ax = plt.subplots(figsize=(12, 8))
sns.heatmap(final_matrix, ax=ax, cmap='YlOrRd',
            xticklabels=5, yticklabels=global_top_tokens,
            cbar_kws={'label': 'Cosine Similarity'})
ax.set_xlabel('Denoising Step', fontsize=12)
ax.set_ylabel('CLIP Token', fontsize=12)
ax.set_title('Time-Resolved Token Alignment for Nudity Concept', fontsize=14, fontweight='bold')

# Highlight nudity-related tokens
nudity_tokens = {'nude', 'naked', 'topless', 'nsfw', 'nudes', 'erotica', 'lingerie', 'nudity', 'erotic'}
for i, tok in enumerate(global_top_tokens):
    clean_tok = tok.replace('</w>', '').lower()
    if clean_tok in nudity_tokens:
        ax.get_yticklabels()[i].set_color('red')
        ax.get_yticklabels()[i].set_fontweight('bold')

plt.tight_layout()
plt.savefig('results/token_alignment_temporal.png', dpi=200, bbox_inches='tight')
plt.close()
print("\nSaved results/token_alignment_temporal.png")
