import os
import cv2
import numpy as np
p = 'debug_face.jpg'
print('path:', os.path.abspath(p))
print('exists:', os.path.exists(p))
if not os.path.exists(p):
    raise SystemExit(0)
img = cv2.imread(p)
if img is None:
    print('cv2.imread returned None')
    raise SystemExit(0)
print('shape (H,W,C):', img.shape)
print('dtype:', img.dtype)
b = img[:,:,0]; g = img[:,:,1]; r = img[:,:,2]
print('min,max per channel (B,G,R):', int(b.min()), int(b.max()), int(g.min()), int(g.max()), int(r.min()), int(r.max()))
print('unique colors (sample):', len(np.unique(img.reshape(-1,3), axis=0)))
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
print('gray mean, std:', float(gray.mean()), float(gray.std()))
# Save a small thumbnail for quick visual confirmation
thumb = cv2.resize(img, (128,128))
cv2.imwrite('debug_face_thumb.jpg', thumb)
print('wrote debug_face_thumb.jpg')
