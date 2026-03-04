from transformers import CLIPProcessor, CLIPModel
from PIL import Image
import torch
import os
import glob

print(" Loading CLIP model")
model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
model.eval()

os.makedirs("embeddings", exist_ok=True)

def get_clip_embedding(image_path):
    image = Image.open(image_path).convert("RGB")
    inputs = processor(images=image, return_tensors="pt")
    with torch.no_grad():
        outputs = model.get_image_features(**inputs)
    embedding = outputs[0] / outputs[0].norm() 
    return embedding

def embed_all(folder_name):
    print(f" Embedding images in: {folder_name}")
    embeddings = {}
    for img_path in sorted(glob.glob(os.path.join(folder_name, "*.jpg"))):
        emb = get_clip_embedding(img_path)
        embeddings[img_path] = emb
    return embeddings

broadcast_embs = embed_all("cropped/broadcast")
tacticam_embs = embed_all("cropped/tacticam")

torch.save(broadcast_embs, "embeddings/broadcast.pt")
torch.save(tacticam_embs, "embeddings/tacticam.pt")
print(" Embeddings saved successfully.")
