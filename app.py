import streamlit as st
import torch
import torch.nn as nn
import torchvision.models as models
import numpy as np
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2

st.set_page_config(page_title="Pneumonia X-ray Demo", layout="centered")

st.title("🫁 Pneumonia Detection from Chest X-ray")
st.write("For research and educational purposes only")

device = torch.device("cpu")

@st.cache_resource
def load_model():
    model = models.efficientnet_b0(pretrained=False)
    model.classifier[1] = nn.Linear(
        model.classifier[1].in_features, 2
    )
    model.load_state_dict(
        torch.load("best_model.pth", map_location=device)
    )
    model.eval()
    return model

model = load_model()

classes = ["NORMAL", "PNEUMONIA"]

transform = A.Compose([
    A.Resize(224,224),
    A.Normalize(mean=(0.5,), std=(0.5,)),
    ToTensorV2()
])

uploaded_file = st.file_uploader(
    "Upload Chest X-ray Image",
    type=["png", "jpg", "jpeg"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded X-ray", use_container_width=True)

    img = np.array(image)
    img = transform(image=img)["image"].unsqueeze(0)

    with torch.no_grad():
        outputs = model(img)
        probs = torch.softmax(outputs, dim=1)[0]

    st.subheader("Prediction")
    st.write(f"🟢 NORMAL: {probs[0]:.3f}")
    st.write(f"🔴 PNEUMONIA: {probs[1]:.3f}")