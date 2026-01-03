from facenet_pytorch import InceptionResnetV1
import torch
import numpy as np
import cv2
import os

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = InceptionResnetV1(pretrained='vggface2').eval().to(device)

def get_embedding(face_rgb):
    # face_rgb: numpy HxWx3 (0-255)
    face = cv2.resize(face_rgb, (160,160))
    face = np.transpose(face, (2,0,1)).astype('float32') / 255.0
    tensor = torch.tensor(face).unsqueeze(0).to(device)
    with torch.no_grad():
        embed = model(tensor).cpu().numpy()[0]
    return embed  # shape (512,)
