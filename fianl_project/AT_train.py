import sys
import os
import argparse
import numpy as np
import yaml
import random
import logging
import cv2
import matplotlib.pyplot as plt
from datetime import datetime
from tqdm import tqdm

import torch
import torch.multiprocessing
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import MultiStepLR
from torch.nn.utils.rnn import pad_sequence

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from dataset.banana_dataset import BananaDataset
    # from model.faster_rcnn import FasterRCNN, get_iou 
    from model.OURS import FasterRCNN, get_iou
    # from model.AT import FasterRCNN, get_iou
except ImportError as e:
    print(f"모듈 Import 에러: {e}")
    sys.exit(1)

torch.multiprocessing.set_sharing_strategy('file_system')
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def set_logger(save_dir):
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    if logger.hasHandlers():
        logger.handlers.clear()
    formatter = logging.Formatter('%(asctime)s - %(message)s')
    fh = logging.FileHandler(os.path.join(save_dir, 'train_log.txt'))
    fh.setFormatter(formatter)
    fh.setLevel(logging.INFO)
    ch = logging.StreamHandler()
    ch.setFormatter(formatter)
    ch.setLevel(logging.INFO)
    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger

def inference_and_save(model, data_loader, device, output_dir='./AT_inference_results', threshold=0.7):
    os.makedirs(output_dir, exist_ok=True)
    model.eval()
    print(f"Start inference on {len(data_loader)} images...")

    with torch.no_grad():
        for i, (images, targets, img_paths) in enumerate(data_loader):
            images = torch.stack(images).float().to(device)
            _, output_dict = model(images)
            
            if isinstance(output_dict, dict):
                outputs = [output_dict]
            else:
                outputs = output_dict

            for img_idx, output in enumerate(outputs):
                img_tensor = images[img_idx].cpu()
                img_np = img_tensor.permute(1, 2, 0).numpy()
                img_np = (img_np * 255).astype(np.uint8)
                img_cv2 = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)

                boxes = output['boxes'].cpu().numpy()
                scores = output['scores'].cpu().numpy()
                labels = output['labels'].cpu().numpy()

                for box, score, label in zip(boxes, scores, labels):
                    if score >= threshold:
                        x1, y1, x2, y2 = box.astype(int)
                        cv2.rectangle(img_cv2, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        class_name = 'Banana' if label == 1 else f'Class {label}'
                        text = f"{class_name}: {score:.2f}"
                        cv2.putText(img_cv2, text, (x1, y1 - 10), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

                if isinstance(img_paths, (list, tuple)):
                      original_filename = os.path.basename(img_paths[img_idx])
                      save_path = os.path.join(output_dir, f"pred_{original_filename}")
                else:
                      save_path = os.path.join(output_dir, f"result_{i}_{img_idx}.jpg")
                cv2.imwrite(save_path, img_cv2)
    print(f"Inference finished! Check the '{output_dir}' directory.")

def calculate_detection_metrics(model, data_loader, device, iou_threshold=0.5, score_threshold=0.05):
    model.eval()
    all_preds = []
    all_gts = []
    
    with torch.no_grad():
        for images, targets, _ in data_loader:
            images = torch.stack(images).float().to(device)
            _, output_dict = model(images)
            if isinstance(output_dict, dict):
                outputs = [output_dict]
            else:
                outputs = output_dict
            
            for i, output in enumerate(outputs):
                pred_boxes = output['boxes'].cpu().numpy()
                pred_scores = output['scores'].cpu().numpy()
                pred_labels = output['labels'].cpu().numpy()
                
                keep = pred_scores >= score_threshold
                all_preds.append({
                    'boxes': pred_boxes[keep],
                    'scores': pred_scores[keep],
                    'labels': pred_labels[keep]
                })
                
                gt_boxes = targets[i]['bboxes'].cpu().numpy()
                gt_labels = targets[i]['labels'].cpu().numpy()
                all_gts.append({'boxes': gt_boxes, 'labels': gt_labels})

    true_positives = []
    scores = []
    num_gt_total = 0
    total_iou_sum = 0.0
    total_tp_count = 0
    
    for i in range(len(all_gts)):
        gt = all_gts[i]
        pred = all_preds[i]
        num_gt_total += len(gt['boxes'])
        if len(pred['boxes']) == 0: continue
            
        sorted_indices = np.argsort(-pred['scores'])
        p_boxes = pred['boxes'][sorted_indices]
        p_scores = pred['scores'][sorted_indices]
        gt_boxes = gt['boxes']
        gt_matched = np.zeros(len(gt_boxes))
        
        for j, p_box in enumerate(p_boxes):
            scores.append(p_scores[j])
            if len(gt_boxes) == 0:
                true_positives.append(0)
                continue
            
            ix1 = np.maximum(gt_boxes[:, 0], p_box[0])
            iy1 = np.maximum(gt_boxes[:, 1], p_box[1])
            ix2 = np.minimum(gt_boxes[:, 2], p_box[2])
            iy2 = np.minimum(gt_boxes[:, 3], p_box[3])
            iw = np.maximum(ix2 - ix1, 0.)
            ih = np.maximum(iy2 - iy1, 0.)
            inters = iw * ih
            uni = ((p_box[2]-p_box[0]) * (p_box[3]-p_box[1]) + 
                   (gt_boxes[:, 2]-gt_boxes[:, 0]) * (gt_boxes[:, 3]-gt_boxes[:, 1]) - inters)
            ious = inters / uni
            iou_max = np.max(ious)
            iou_argmax = np.argmax(ious)
            
            if iou_max >= iou_threshold:
                if gt_matched[iou_argmax] == 0:
                    true_positives.append(1)
                    gt_matched[iou_argmax] = 1
                    total_iou_sum += iou_max
                    total_tp_count += 1
                else:
                    true_positives.append(0)
            else:
                true_positives.append(0)

    avg_iou = total_iou_sum / total_tp_count if total_tp_count > 0 else 0.0
    if num_gt_total == 0: return 0.0, 0.0, 0.0, 0.0, 0.0

    true_positives = np.array(true_positives)
    scores = np.array(scores)
    sorted_indices = np.argsort(-scores)
    true_positives = true_positives[sorted_indices]
    
    cum_tp = np.cumsum(true_positives)
    cum_fp = np.cumsum(1 - true_positives)
    precisions = cum_tp / (cum_tp + cum_fp + 1e-6)
    recalls = cum_tp / (num_gt_total + 1e-6)
    
    mrec = np.concatenate(([0.], recalls, [1.]))
    mpre = np.concatenate(([0.], precisions, [0.]))
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = np.maximum(mpre[i - 1], mpre[i])
    i = np.where(mrec[1:] != mrec[:-1])[0]
    ap = np.sum((mrec[i + 1] - mrec[i]) * mpre[i + 1])

    f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-6)
    best_f1 = np.max(f1_scores) if len(f1_scores) > 0 else 0.0
    final_prec = precisions[-1] if len(precisions) > 0 else 0.0
    final_rec = recalls[-1] if len(recalls) > 0 else 0.0

    model.train()
    return ap, final_prec, final_rec, best_f1, avg_iou

def plot_metrics_advanced(train_losses, val_ious, val_maps, val_f1s, val_precs, val_recs, save_dir):
    epochs = range(1, len(train_losses) + 1)
    plt.figure(figsize=(18, 10))
    
    metrics = [
        (train_losses, 'Train Loss', 'r-o'),
        (val_ious, 'Val Avg IoU', 'b-o'),
        (val_maps, 'Val mAP@0.5', 'g-s'),
        (val_f1s, 'Val F1 Score', 'm-^'),
        (val_precs, 'Val Precision', 'c-d'),
        (val_recs, 'Val Recall', 'k-x')
    ]
    
    for idx, (data, title, fmt) in enumerate(metrics):
        plt.subplot(2, 3, idx + 1)
        plt.plot(epochs, data, fmt, label=title)
        plt.title(title)
        plt.grid(True); plt.legend()
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'training_metrics_full.png'))
    plt.close()

def pgd_attack(model, images, targets, device, eps, alpha, steps):
    images_adv = images.clone().detach().to(device)
    images_adv.requires_grad = True

    images_adv = images_adv + torch.empty_like(images_adv).uniform_(-eps, eps)
    images_adv = torch.clamp(images_adv, 0, 1).detach()
    images_adv.requires_grad = True

    for _ in range(steps):
        rpn_output, frcnn_output = model(images_adv, targets)
        
        rpn_loss = rpn_output['rpn_classification_loss'] + rpn_output['rpn_localization_loss']
        frcnn_loss = frcnn_output['frcnn_classification_loss'] + frcnn_output['frcnn_localization_loss']
        total_loss = rpn_loss + frcnn_loss

        model.zero_grad()
        if images_adv.grad is not None:
            images_adv.grad.data.zero_()
            
        total_loss.backward()

        with torch.no_grad():
            grad = images_adv.grad
            images_adv = images_adv + alpha * grad.sign()

            delta = torch.clamp(images_adv - images, min=-eps, max=eps)
            images_adv = torch.clamp(images + delta, min=0, max=1) 
            
        images_adv.requires_grad = True

    return images_adv.detach()

def train(args):
    with open(args.config_path, 'r') as file:
        try:
            config = yaml.safe_load(file)
        except yaml.YAMLError as exc:
            print(exc)
            return

    dataset_config = config['dataset_params']
    model_config = config['model_params']
    train_config = config['train_params']

    use_pgd = train_config.get('use_pgd', False) 
    pgd_eps = train_config.get('pgd_eps', 0.03) 
    pgd_alpha = train_config.get('pgd_alpha', 0.01) 
    pgd_steps = train_config.get('pgd_steps', 10)

    save_dir = './AT_results'
    os.makedirs(save_dir, exist_ok=True)
    logger = set_logger(save_dir)
    
    logger.info(f"Config Loaded: {config}")
    if use_pgd:
        logger.info(f"PGD Attack Enabled: eps={pgd_eps}, alpha={pgd_alpha}, steps={pgd_steps}")
    else:
        logger.info("PGD Attack Disabled (Standard Training)")
    
    seed = train_config['seed']
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(seed)

    train_dataset_obj = BananaDataset('train',
                                      im_dir=dataset_config['im_train_path'],
                                      ann_dir=dataset_config['ann_train_path'])
    train_loader = DataLoader(train_dataset_obj,
                              batch_size=train_config.get('batch_size', 4),
                              shuffle=True,
                              num_workers=4,
                              collate_fn=lambda x: tuple(zip(*x)))

    val_im_path = dataset_config.get('im_val_path', dataset_config['im_train_path']) 
    val_ann_path = dataset_config.get('ann_val_path', dataset_config['ann_train_path'])
    val_dataset_obj = BananaDataset('val', im_dir=val_im_path, ann_dir=val_ann_path)
    val_loader = DataLoader(val_dataset_obj,
                            batch_size=1,
                            shuffle=False,
                            num_workers=2,
                            collate_fn=lambda x: tuple(zip(*x)))

    faster_rcnn_model = FasterRCNN(model_config, num_classes=dataset_config['num_classes'])
    faster_rcnn_model.to(device)
    
    optimizer = torch.optim.SGD(params=filter(lambda p: p.requires_grad, faster_rcnn_model.parameters()),
                                lr=train_config['lr'],
                                weight_decay=5E-4,
                                momentum=0.9)
    scheduler = MultiStepLR(optimizer, milestones=train_config['lr_steps'], gamma=0.1)

    if not os.path.exists(train_config['task_name']):
        os.mkdir(train_config['task_name'])

    epoch_train_losses = []
    epoch_val_ious = []
    epoch_val_maps = []
    epoch_val_f1s = []
    epoch_val_precs = []
    epoch_val_recs = []
    
    acc_steps = train_config['acc_steps']
    num_epochs = train_config['num_epochs']
    step_count = 1

    logger.info("Training Started...")

    for epoch in range(num_epochs):
        faster_rcnn_model.train()
        total_epoch_loss = 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}")
        for im, target, fname in pbar:
            images = torch.stack(im).float().to(device)
            
            bboxes_list = [t['bboxes'].float().to(device) for t in target]
            labels_list = [t['labels'].long().to(device) for t in target]

            if len(bboxes_list) == 1:
                final_bboxes = bboxes_list[0]
                final_labels = labels_list[0]
            else:
                final_bboxes = pad_sequence(bboxes_list, batch_first=True, padding_value=-1)
                final_labels = pad_sequence(labels_list, batch_first=True, padding_value=-1)

            targets = {
                'bboxes': final_bboxes,
                'labels': final_labels
            }

            if use_pgd:
                images_input = pgd_attack(
                    model=faster_rcnn_model,
                    images=images,
                    targets=targets,
                    device=device,
                    eps=pgd_eps,
                    alpha=pgd_alpha,
                    steps=pgd_steps
                )
            else:
                images_input = images

            rpn_output, frcnn_output = faster_rcnn_model(images_input, targets)
            
            rpn_loss = rpn_output['rpn_classification_loss'] + rpn_output['rpn_localization_loss']
            frcnn_loss = frcnn_output['frcnn_classification_loss'] + frcnn_output['frcnn_localization_loss']
            loss = rpn_loss + frcnn_loss
            
            total_epoch_loss += loss.item()
            
            loss = loss / acc_steps
            loss.backward()
            
            if step_count % acc_steps == 0:
                optimizer.step()
                optimizer.zero_grad()
            step_count += 1
            
            pbar.set_postfix({'Loss': loss.item() * acc_steps, 'Mode': 'Adv' if use_pgd else 'Clean'})

        avg_loss = total_epoch_loss / len(train_loader)
        epoch_train_losses.append(avg_loss)
        logger.info(f"Epoch [{epoch+1}] Avg Loss: {avg_loss:.4f}")

        logger.info("Evaluating Metrics...")
        map_val, prec_val, rec_val, f1_val, avg_iou = calculate_detection_metrics(faster_rcnn_model, val_loader, device)
        
        epoch_val_maps.append(map_val)
        epoch_val_f1s.append(f1_val)
        epoch_val_ious.append(avg_iou)
        epoch_val_precs.append(prec_val)
        epoch_val_recs.append(rec_val)
        
        logger.info(f" >> Val mAP: {map_val:.4f} | F1: {f1_val:.4f} | IoU: {avg_iou:.4f} | Rec: {rec_val:.4f}")
        
        plot_metrics_advanced(epoch_train_losses, epoch_val_ious, epoch_val_maps, 
                              epoch_val_f1s, epoch_val_precs, epoch_val_recs, save_dir)
        
        ckpt_path = os.path.join(train_config['task_name'], f"{train_config['ckpt_name']}_epoch_{epoch+1}.pth")
        torch.save(faster_rcnn_model.state_dict(), ckpt_path)
        
        scheduler.step()

    logger.info('Done Training...')
    
    print("Start running inference on validation set...")
    inference_and_save(
        model=faster_rcnn_model,
        data_loader=val_loader,
        device=device,
        output_dir='./AT_inference_results',
        threshold=0.5
    )    

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', dest='config_path', type=str, required=True, help='path to config file')
    args = parser.parse_args()
    
    train(args)