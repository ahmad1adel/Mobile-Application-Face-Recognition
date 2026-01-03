import cv2, os
from src.detectors.yolo_detector import detect_faces_with_boxes

img_path = 'test.jpg'
img = cv2.imread(img_path)
if img is None:
    raise SystemExit('test.jpg not found')
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
boxes = detect_faces_with_boxes(img_rgb)
print('boxes:', boxes)
# draw boxes on BGR copy
vis = img.copy()
for i,(x1,y1,x2,y2,score) in enumerate(boxes):
    cv2.rectangle(vis, (x1,y1), (x2,y2), (0,255,0), 2)
    cv2.putText(vis, f'{score:.2f}', (x1, y1-6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)
cv2.imwrite('detection_overlay.jpg', vis)
# save each cropped face
for i,(x1,y1,x2,y2,score) in enumerate(boxes):
    face = img_rgb[y1:y2, x1:x2]
    if face.size == 0:
        continue
    face = cv2.resize(face, (160,160))
    cv2.imwrite(f'detected_face_{i}.jpg', cv2.cvtColor(face, cv2.COLOR_RGB2BGR))
print('wrote detection_overlay.jpg and detected_face_*.jpg')
