import torch
import torch.nn as nn
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

class Evaluator:
    def __init__(self, model, device='cpu'):
        self.model = model.to(device)
        self.device = device

    def train_epoch(self, loader, optimizer, criterion):
        self.model.train()
        total_loss = 0
        for batch in loader:
            # Handle PyG Data batches vs standard Tensor batches
            if hasattr(batch, 'x'): # PyG Batch
                x, y, edge_index = batch.x.to(self.device), batch.y.to(self.device), batch.edge_index.to(self.device)
                # Assign batch attribute to x for use in SGTN
                x.batch = batch.batch.to(self.device) if hasattr(batch, 'batch') else None
                optimizer.zero_grad()
                out, _ = self.model(x, edge_index) # SGTN returns (logits, probs)
            else: # Standard Tensor Batch
                x, y = batch[0].to(self.device), batch[1].to(self.device)
                optimizer.zero_grad()
                out = self.model(x)
                
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        return total_loss / len(loader)

    def evaluate(self, loader, qvfs_selector=None):
        self.model.eval()
        preds = []
        targets = []
        probs_list = []
        
        with torch.no_grad():
            for batch in loader:
                if hasattr(batch, 'x'):
                    x, y, edge_index = batch.x.to(self.device), batch.y.to(self.device), batch.edge_index.to(self.device)
                    # Assign batch attribute to x for use in SGTN
                    x.batch = batch.batch.to(self.device) if hasattr(batch, 'batch') else None
                    
                    # Ablation: Apply QVFS if provided
                    if qvfs_selector:
                        # Dummy QVFS pass or mask application
                        # x = qvfs_selector(x)
                        pass
                        
                    logits, probs = self.model(x, edge_index)
                else:
                    x, y = batch[0].to(self.device), batch[1].to(self.device)
                    logits = self.model(x)
                    probs = torch.softmax(logits, dim=1)
                
                preds.extend(torch.argmax(logits, dim=1).cpu().numpy())
                targets.extend(y.cpu().numpy())
                probs_list.extend(probs.cpu().numpy())
        
        # Calculate Metrics
        acc = accuracy_score(targets, preds)
        f1 = f1_score(targets, preds, average='macro')
        try:
            auc = roc_auc_score(targets, probs_list, multi_class='ovr')
        except:
            auc = 0.0 # Handle cases with missing classes in batch
            
        return {'accuracy': acc, 'f1_macro': f1, 'auc': auc}
