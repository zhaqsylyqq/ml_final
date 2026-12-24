# Final project. 23B031056 Abdimutalipov Zhaxylyk, 23B030302 Kydyrbek Yerkezhan
# CLIP zero-shot features from photos: photo type + how worn the car looks

import os

import numpy as np
import open_clip
import torch
from PIL import Image

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_NAME = "ViT-B-32"
PRETRAINED = "laion2b_s34b_b79k"

TYPES = {
    "exterior": ["a photo of a car from outside", "a car parked on the street", "the back of a car"],
    "seats": ["a photo of car seats", "the interior of a car with seats"],
    "steering_wheel": ["a photo of a car steering wheel"],
    "dashboard": ["a photo of a car dashboard with odometer", "a car instrument cluster"],
    "engine": ["a photo of a car engine bay under the hood"],
    "other": ["a document", "a car wheel close up", "an open car trunk", "a screenshot"],
}
INTERIOR = ["seats", "steering_wheel", "dashboard"]

# worn vs clean prompts, separate for interior and exterior
WORN_IN = ["a heavily worn steering wheel", "a worn and dirty driver seat", "an old car interior with cracked leather",
           "worn out car pedals", "a dirty old car interior"]
CLEAN_IN = ["a new clean steering wheel", "a clean driver seat like new", "a new car interior in perfect condition",
            "new car pedals", "a clean modern car interior"]
WORN_OUT = ["an old rusty car with scratches", "a car with damaged paint and dents"]
CLEAN_OUT = ["a new shiny car without scratches", "a car with perfect paint"]


class ClipModel:
    def __init__(self):
        model, _, prep = open_clip.create_model_and_transforms(MODEL_NAME, pretrained=PRETRAINED)
        self.model = model.to(DEVICE).eval()
        self.prep = prep
        self.tokenizer = open_clip.get_tokenizer(MODEL_NAME)
        self.type_names = list(TYPES)
        self.type_vecs = torch.stack([self.text_vec(TYPES[t]) for t in self.type_names])
        self.wear_in = torch.stack([self.text_vec(WORN_IN), self.text_vec(CLEAN_IN)])
        self.wear_out = torch.stack([self.text_vec(WORN_OUT), self.text_vec(CLEAN_OUT)])

    @torch.no_grad()
    def text_vec(self, prompts):
        # mean vector of several prompts
        v = self.model.encode_text(self.tokenizer(prompts).to(DEVICE))
        v = v / v.norm(dim=-1, keepdim=True)
        v = v.mean(0)
        return v / v.norm()

    @torch.no_grad()
    def encode(self, images):
        v = self.model.encode_image(torch.stack(images).to(DEVICE))
        return v / v.norm(dim=-1, keepdim=True)

    def scores(self, vecs):
        types = (100 * vecs @ self.type_vecs.T).softmax(-1)
        # wear score = how much closer the photo is to "worn" than to "clean" text
        # (difference, not softmax: softmax was almost always 0.00)
        wear_in = 100 * (vecs @ self.wear_in[0] - vecs @ self.wear_in[1])
        wear_out = 100 * (vecs @ self.wear_out[0] - vecs @ self.wear_out[1])
        return types.cpu().numpy(), wear_in.cpu().numpy(), wear_out.cpu().numpy()


def aggregate(vecs, types, wear_in, wear_out, type_names):
    # photo rows of one ad -> one row of features
    best = [type_names[i] for i in types.argmax(1)]
    inside = np.array([b in INTERIOR for b in best])
    outside = np.array([b == "exterior" for b in best])
    wear = np.where(inside, wear_in, wear_out)
    row = {
        "n_img": len(vecs),
        "n_interior": int(inside.sum()),
        "wear_mean": float(wear.mean()),
        "wear_max": float(wear.max()),
        "wear_interior": float(wear_in[inside].mean()) if inside.any() else np.nan,
        "wear_exterior": float(wear_out[outside].mean()) if outside.any() else np.nan,
    }
    for t in type_names:
        row["type_" + t] = float(np.mean([b == t for b in best]))
    emb = vecs.mean(0)
    return row, (emb / np.linalg.norm(emb)).astype("float16")


def load_image(path):
    return Image.open(path).convert("RGB")


def features_from_images(clip, images):
    # used by the api for one car
    vecs = clip.encode([clip.prep(im) for im in images])
    types, wear_in, wear_out = clip.scores(vecs)
    return aggregate(vecs.cpu().numpy(), types, wear_in, wear_out, clip.type_names)
