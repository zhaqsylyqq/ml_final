# Final project. 23B031056 Abdimutalipov Zhaxylyk, 23B030302 Kydyrbek Yerkezhan
# CLIP zero-shot check of one photo: photo type + is it closer to "worn" or "clean" text

import open_clip
import torch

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

    def check_photo(self, image):
        vecs = self.encode([self.prep(image)])
        types, wear_in, wear_out = self.scores(vecs)
        kind = self.type_names[int(types[0].argmax())]
        wear = float(wear_in[0] if kind in INTERIOR else wear_out[0])
        return {"photo_type": kind, "type_prob": round(float(types[0].max()), 2), "wear_score": round(wear, 2),
                "closer_to": "worn" if wear > 0 else "clean"}
