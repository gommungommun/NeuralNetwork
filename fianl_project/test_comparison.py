import sys
import os
import argparse
import yaml
import numpy as np
import torch
import matplotlib.pyplot as plt
from datetime import datetime
from tqdm import tqdm
from torch.utils.data import DataLoader
from torch.nn.utils.rnn import pad_sequence

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from dataset.banana_dataset import BananaDataset
    from model.OURS import FasterRCNN 
except ImportError as e:
    print(f"Error: {e}")
    sys.exit(1)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def pgd_attack(model, images, targets, device, eps=0.03, alpha=0.01, steps=10):
    images_adv = images.clone().detach().to(device)
    images_adv.requires_grad = True
    model.train()

    for _ in range(steps):
        rpn_output, frcnn_output = model(images_adv, targets)
        
        loss = rpn_output['rpn_classification_loss'] + rpn_output['rpn_localization_loss'] + \
               frcnn_output['frcnn_classification_loss'] + frcnn_output['frcnn_localization_loss']

        model.zero_grad()
        if images_adv.grad is not None:
            images_adv.grad.data.zero_()
        loss.backward()

        with torch.no_grad():
            grad = images_adv.grad
            if grad is None: 
                grad = torch.zeros_like(images_adv)
            images_adv = images_adv + alpha * grad.sign()
            delta = torch.clamp(images_adv - images, min=-eps, max=eps)
            images_adv = torch.clamp(images + delta, min=0, max=1)
            
        images_adv.requires_grad = True

    return images_adv.detach()

def evaluate_model(model, data_loader, device, mode='clean', pgd_params=None):
    model.eval()
    all_preds = []
    all_gts = []
    
    desc = f"Eval {mode}"
    
    for images, targets, _ in tqdm(data_loader, leave=False, desc=desc):
        images = torch.stack(images).float().to(device)
        
        bboxes_list = [t['bboxes'].to(device) for t in targets]
        labels_list = [t['labels'].to(device) for t in targets]

        stacked_bboxes = pad_sequence(bboxes_list, batch_first=True, padding_value=-1)
        stacked_labels = pad_sequence(labels_list, batch_first=True, padding_value=-1)

        target_input = {
            'bboxes': stacked_bboxes, 
            'labels': stacked_labels
        }
        
        if mode == 'attack':
            images_input = pgd_attack(model, images, target_input, device, 
                                      eps=pgd_params['eps'], 
                                      alpha=pgd_params['alpha'], 
                                      steps=pgd_params['steps'])
        else:
            images_input = images

        model.eval()
        with torch.no_grad():
            output_raw = model(images_input)
            
            if isinstance(output_raw, tuple):
                _, output_dict = output_raw
            else:
                output_dict = output_raw
                
            if isinstance(output_dict, dict): 
                outputs = [output_dict]
            else: 
                outputs = output_dict

        for i, output in enumerate(outputs):
            keep = output['scores'].cpu().numpy() >= 0.05
            all_preds.append({
                'boxes': output['boxes'].cpu().numpy()[keep],
                'scores': output['scores'].cpu().numpy()[keep],
                'labels': output['labels'].cpu().numpy()[keep]
            })
            all_gts.append({
                'boxes': targets[i]['bboxes'].cpu().numpy(),
                'labels': targets[i]['labels'].cpu().numpy()
            })

    return compute_map(all_preds, all_gts)

def compute_map(all_preds, all_gts, iou_thresh=0.5):
    total_tp = []; total_scores = []; num_gt = 0
    for i in range(len(all_gts)):
        gt = all_gts[i]; pred = all_preds[i]
        num_gt += len(gt['boxes'])
        if len(pred['boxes']) == 0: continue
        
        idx = np.argsort(-pred['scores'])
        p_boxes = pred['boxes'][idx]; p_scores = pred['scores'][idx]
        gt_boxes = gt['boxes']; matched = np.zeros(len(gt_boxes))
        
        for j, p_box in enumerate(p_boxes):
            total_scores.append(p_scores[j])
            if len(gt_boxes) == 0: total_tp.append(0); continue
            
            ix1 = np.maximum(gt_boxes[:,0], p_box[0]); iy1 = np.maximum(gt_boxes[:,1], p_box[1])
            ix2 = np.minimum(gt_boxes[:,2], p_box[2]); iy2 = np.minimum(gt_boxes[:,3], p_box[3])
            inter = np.maximum(ix2-ix1, 0.) * np.maximum(iy2-iy1, 0.)
            union = (p_box[2]-p_box[0])*(p_box[3]-p_box[1]) + (gt_boxes[:,2]-gt_boxes[:,0])*(gt_boxes[:,3]-gt_boxes[:,1]) - inter
            iou = inter / (union + 1e-6)
            
            if np.max(iou) >= iou_thresh and matched[np.argmax(iou)] == 0:
                total_tp.append(1); matched[np.argmax(iou)] = 1
            else: total_tp.append(0)
            
    if num_gt == 0: return 0.0
    
    total_tp = np.array(total_tp); total_scores = np.array(total_scores)
    idx = np.argsort(-total_scores); total_tp = total_tp[idx]
    cum_tp = np.cumsum(total_tp); cum_fp = np.cumsum(1 - total_tp)
    rec = cum_tp / num_gt; prec = cum_tp / (cum_tp + cum_fp + 1e-6)
    
    mrec = np.concatenate(([0.], rec, [1.])); mpre = np.concatenate(([0.], prec, [0.]))
    for i in range(mpre.size - 1, 0, -1): mpre[i - 1] = np.maximum(mpre[i - 1], mpre[i])
    i = np.where(mrec[1:] != mrec[:-1])[0]
    return np.sum((mrec[i + 1] - mrec[i]) * mpre[i + 1])

def save_and_plot_results(results, out_dir="robustness_results"):
    if not results: return
    os.makedirs(out_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    model_names = list(results.keys())
    clean_vals = [results[n]["clean"] for n in model_names]
    robust_vals = [results[n]["robust"] for n in model_names]

    x = np.arange(len(model_names)); width = 0.35

    plt.figure(figsize=(10, 6))
    plt.bar(x - width/2, clean_vals, width, label="Clean mAP", color='skyblue')
    plt.bar(x + width/2, robust_vals, width, label="Robust mAP (PGD)", color='salmon')
    plt.xticks(x, model_names, rotation=15, ha="right")
    plt.ylim(0, 1.0)
    plt.ylabel("mAP")
    plt.title("Robustness Comparison (Clean vs PGD)")
    plt.legend()
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()

    fig_path = os.path.join(out_dir, f"robustness_bar_{ts}.png")
    plt.savefig(fig_path, dpi=200)
    plt.close()

    drops = [c - r for c, r in zip(clean_vals, robust_vals)]
    plt.figure(figsize=(10, 6))
    bars = plt.bar(x, drops, color='orange', alpha=0.7)
    plt.xticks(x, model_names, rotation=15, ha="right")
    plt.ylabel("mAP Drop (Clean - Robust)")
    plt.title("Performance Drop under PGD Attack")
    
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2.0, height, f'{height:.4f}', ha='center', va='bottom')

    plt.tight_layout()
    drop_path = os.path.join(out_dir, f"robustness_drop_{ts}.png")
    plt.savefig(drop_path, dpi=200)
    plt.close()

    print(f"\n[Results Saved]")
    print(f"- Bar Chart : {fig_path}")
    print(f"- Drop Chart: {drop_path}")

def main(args):
    with open(args.config, 'r') as f: config = yaml.safe_load(f)
    dataset_cfg = config['dataset_params']
    model_cfg = config['model_params']
    
    val_dataset = BananaDataset('val', 
                                im_dir=dataset_cfg.get('im_val_path', dataset_cfg['im_train_path']), 
                                ann_dir=dataset_cfg.get('ann_val_path', dataset_cfg['ann_train_path']))
    
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False, 
                            num_workers=2, collate_fn=lambda x: tuple(zip(*x)))
    
    model = FasterRCNN(model_cfg, num_classes=dataset_cfg['num_classes']).to(device)
    
    checkpoints = {
        "Vanilla (Standard)": args.vanilla_ckpt,
        "Ours (Adversarial)": args.ours_ckpt
    }
    
    pgd_settings = {'eps': 0.03, 'alpha': 0.01, 'steps': 10}
    results = {}

    print("\n" + "="*50)
    print(" STARTING ROBUSTNESS COMPARISON TEST ")
    print("="*50)

    for name, ckpt_path in checkpoints.items():
        if ckpt_path is None: continue
        if not os.path.exists(ckpt_path):
            print(f"Skipping {name}: Checkpoint not found at {ckpt_path}")
            continue
            
        print(f"\nTarget Model: {name}")
        print(f"Loading weights from: {ckpt_path}")
        try:
            model.load_state_dict(torch.load(ckpt_path, map_location=device))
        except Exception as e:
            print(f"Error loading {name}: {e}")
            continue
        
        clean_map = evaluate_model(model, val_loader, device, mode='clean')
        print(f" -> Clean mAP: {clean_map:.4f}")
        
        robust_map = evaluate_model(model, val_loader, device, mode='attack', pgd_params=pgd_settings)
        print(f" -> Robust mAP (PGD): {robust_map:.4f}")
        
        results[name] = {'clean': clean_map, 'robust': robust_map}

    print("\n" + "="*60)
    print(f"{'Model Name':<25} | {'Clean mAP':<12} | {'Robust mAP (PGD)':<15}")
    print("-" * 60)
    for name, metrics in results.items():
        print(f"{name:<25} | {metrics['clean']*100:.2f}%       | {metrics['robust']*100:.2f}%")
    print("="*60)

    if len(results) > 0:
        save_and_plot_results(results, out_dir=args.out_dir)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True)
    parser.add_argument('--vanilla_ckpt', type=str, default=None)
    parser.add_argument('--ours_ckpt', type=str, default=None)
    parser.add_argument('--out_dir', type=str, default="robustness_results")
    args = parser.parse_args()
    
    main(args)