import torch
import os
import pandas as pd
import numpy as np
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms.functional as FT

class BananaDataset(Dataset):
    def __init__(self, split, im_dir, ann_dir, transforms=None):
        self.split = split 
        self.im_dir = im_dir
        self.ann_dir = ann_dir 
        self.transforms = transforms
        
        self.classes = ['banana'] 
        
        self.im_infos = self.load_images_and_anns()

    def load_images_and_anns(self):
        im_infos = []
        csv_file = self.ann_dir
        
        df = pd.read_csv(csv_file)
        df = df.set_index('img_name')
        unique_imgs = sorted(df.index.unique())
        
        for img_name in unique_imgs:
            filename = os.path.join(self.im_dir, img_name)
            
            annots = df.loc[img_name]
            if isinstance(annots, pd.Series):
                annots = annots.to_frame().T
            
            detections = []
            for _, row in annots.iterrows():
                label = int(row['label']) + 1 
                
                bbox = [
                    float(row['xmin']),
                    float(row['ymin']),
                    float(row['xmax']),
                    float(row['ymax'])
                ]
                
                detections.append({
                    'label': label,
                    'bbox': bbox
                })
            
            im_infos.append({
                'filename': filename,
                'detections': detections
            })
            
        return im_infos

    def __getitem__(self, idx):
        im_info = self.im_infos[idx]
        img_path = im_info['filename']
        
        im = Image.open(img_path).convert("RGB")
        if self.transforms:
             im, target_dict = self.transforms(im, im_info['detections']) 
        else:
             im = FT.to_tensor(im)

        if self.transforms and isinstance(target_dict, dict):
             target = target_dict
        else:
            bboxes = []
            labels = []
            for det in im_info['detections']:
                bboxes.append(det['bbox'])
                labels.append(det['label'])
            
            bboxes = torch.tensor(bboxes, dtype=torch.float32)
            labels = torch.tensor(labels, dtype=torch.int64)
            
            target = {
                'bboxes': bboxes, 
                'labels': labels  
            }
        
        return im, target, img_path

    def __len__(self):
        return len(self.im_infos)