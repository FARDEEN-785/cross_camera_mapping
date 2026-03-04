#  Cross-Camera Player Mapping - Soccer Analytics

# Project Objective

Given two videos from different angles (`broadcast.mp4` and `tacticam.mp4`), the goal is to detect players and ensure each one retains a consistent identity across both feeds.


# Task Summary

- Detected players using a custom fine-tuned YOLOv11 model(The model which was given)
- Cropped player images from both videos
- Extracted visual features using the CLIP vision encoder
- Matched players across cameras using cosine similarity on CLIP embeddings

---

# Folder Structure
cross_camera_mapping/
 broadcast.mp4
 tacticam.mp4
 model.pt
 detect_and_crop.py
 extract_embeddings.py
 match_players.py
 cropped/
   broadcast/
   tacticam/
 embeddings/
   broadcast.pt
   tacticam.pt

  

