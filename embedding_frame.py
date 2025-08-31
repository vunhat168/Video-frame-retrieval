import os
import glob
import json
import torch
import clip
import pandas as pd
import numpy as np
from PIL import Image
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, Batch
from dotenv import load_dotenv

load_dotenv()
QDRANT_DB_URL = os.getenv("QDRANT_DB_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")

def build_dataframe(base_path):
    data = []
    for type_path in glob.glob(os.path.join(base_path, "*/")):
        type_name = os.path.basename(os.path.dirname(type_path))
        for video_path in glob.glob(os.path.join(type_path, "*/")):
            video_name = os.path.basename(os.path.dirname(video_path))
            for image_path in glob.glob(os.path.join(video_path, "*.jpg")):
                data.append([type_name, video_name, image_path])
    return pd.DataFrame(data, columns=["Type", "Video", "Image_path"])

def load_clip_model():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, preprocess = clip.load("ViT-L/14", device=device)
    return model, preprocess

def image_embed(image_path, model, preprocess):
    image = preprocess(Image.open(image_path)).unsqueeze(0)
    with torch.no_grad():
        features = model.encode_image(image)
        features /= features.norm(dim=-1, keepdim=True)
    return features.cpu().numpy().squeeze()

def save_to_qdrant(df, model, preprocess, device, client, collection_name, batch_size=500):
    df["Image_feature"] = df["Image_path"].apply(
        lambda path: image_embed(path, model, preprocess).tolist()
    )

    n = len(df)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        batch_idx = df.index[start:end]   
        batch = df.loc[batch_idx]          

        client.upsert(
            collection_name=collection_name,
            points=Batch(
                ids=batch.index.to_list(),
                vectors=batch["Image_feature"].to_list(),
                payloads=batch.drop("Image_feature", axis=1).to_dict(orient="records")
            )
        )
        print(f"✅ Uploaded rows {start}–{end-1}")