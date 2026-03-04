import torch
import torch.nn.functional as F
import os


broadcast_embs = torch.load("embeddings/broadcast.pt")
tacticam_embs = torch.load("embeddings/tacticam.pt")


broadcast_items = list(broadcast_embs.items())
tacticam_items = list(tacticam_embs.items())

matched_players = {}

print(" Matching players using cosine similarity")

for t_path, t_emb in tacticam_items:
    best_sim = -1
    best_match = None

    for b_path, b_emb in broadcast_items:
        sim = F.cosine_similarity(t_emb, b_emb, dim=0)
        if sim > best_sim:
            best_sim = sim
            best_match = b_path

    matched_players[t_path] = (best_match, best_sim.item())

for i, (t_path, (b_path, sim)) in enumerate(matched_players.items(), 1):
    print(f"{i:02d}. {os.path.basename(t_path)}  {os.path.basename(b_path)}  | Similarity: {sim:.4f}")
