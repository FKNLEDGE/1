"""
Complete Proto+DANN Framework for CD-SED
Paper: "A Holistic Fusion Framework for Cross-Domain Sparse Event Detection"

Integrates:
- Hybrid Multi-Scale Encoder (CNN-LSTM-Transformer)
- Prototypical Head (for sparsity)
- DANN Head (for domain shift)
- Joint Learning Objective (Eq. 6)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoder import HybridMultiScaleEncoder
from .proto_head import PrototypicalHead
from .dann_head import DANNHead


class PrototypicalDANNFramework(nn.Module):
    """
    Complete CD-SED framework combining:
    1. Hybrid encoder for heterogeneous sensor fusion
    2. Prototypical head for sparse event detection
    3. DANN head for domain adaptation
    
    Paper Section 3.3: "Holistic Fusion Framework Architecture"
    Loss (Eq. 6): L = L_proto + λ*L_domain + α*||θ||_1
    """
    
    def __init__(self, config):
        super(PrototypicalDANNFramework, self).__init__()
        
        self.config = config
        
        # Hybrid Multi-Scale Encoder (Section 3.3.1)
        self.encoder = HybridMultiScaleEncoder(config)
        
        # Prototypical Head (Section 3.3.2, Eq. 1-4)
        self.proto_head = PrototypicalHead(
            embedding_dim=config['model']['embedding_dim'],
            n_way=config['model']['prototypical']['n_way'],
            k_shot=config['model']['prototypical']['k_shot'],
            q_query=config['model']['prototypical']['q_query'],
            distance_metric=config['model']['prototypical']['distance_metric'],
            temperature=config['model']['prototypical']['temperature']
        )
        
        # DANN Head (Section 3.3.2, Eq. 5)
        self.dann_head = DANNHead(
            embedding_dim=config['model']['embedding_dim'],
            grl_lambda=config['model']['dann']['grl_lambda'],
            hidden_dim=config['model']['dann']['hidden_dim'],
            dropout=config['model']['dann']['dropout']
        )
        
        # Loss weights (Eq. 6)
        self.lambda_proto = config['training']['lambda_proto']
        self.lambda_dann = config['training']['lambda_dann']
        self.alpha_l1 = config['training']['alpha_l1']
        
    def encode(self, high_freq, low_freq):
        """Encode input data to embeddings."""
        return self.encoder(high_freq, low_freq)
    
    def forward_episode(self, support_high_freq, support_low_freq, support_labels,
                       query_high_freq, query_low_freq, query_labels,
                       target_high_freq=None, target_low_freq=None):
        """
        Forward pass for one training episode.
        Paper Section 3.4.1: "Episodic prototypical training"
        """
        # Encode support set
        support_embeddings = self.encoder(support_high_freq, support_low_freq)
        
        # Encode query set
        query_embeddings = self.encoder(query_high_freq, query_low_freq)
        
        # Prototypical loss (Eq. 4)
        proto_loss, proto_probs = self.proto_head(
            support_embeddings, support_labels,
            query_embeddings, query_labels
        )
        
        # DANN loss (Eq. 5)
        dann_loss = torch.tensor(0.0, device=proto_loss.device)
        if target_high_freq is not None and target_low_freq is not None:
            target_embeddings = self.encoder(target_high_freq, target_low_freq)
            all_embeddings = torch.cat([query_embeddings, target_embeddings], dim=0)

            n_source = query_embeddings.size(0)
            n_target = target_embeddings.size(0)
            domain_labels = torch.cat([
                torch.zeros(n_source, dtype=torch.long, device=proto_loss.device),
                torch.ones(n_target, dtype=torch.long, device=proto_loss.device)
            ])

            dann_loss, domain_probs = self.dann_head(all_embeddings, domain_labels)
        
        # L1 regularization (Eq. 6)
        l1_reg = torch.tensor(0.0, device=proto_loss.device)
        for param in self.parameters():
            l1_reg += torch.sum(torch.abs(param))
        
        # Total loss (Eq. 6): L = L_proto + λ*L_domain + α*||θ||_1
        total_loss = (self.lambda_proto * proto_loss + 
                     self.lambda_dann * dann_loss + 
                     self.alpha_l1 * l1_reg)
        
        # Collect losses
        losses_dict = {
            'total_loss': total_loss.item(),
            'proto_loss': proto_loss.item(),
            'dann_loss': dann_loss.item(),
            'l1_reg': l1_reg.item()
        }
        
        # Collect metrics
        with torch.no_grad():
            pred_classes = torch.argmax(proto_probs, dim=1)
            accuracy = (pred_classes == query_labels).float().mean().item()
        
        metrics_dict = {
            'accuracy': accuracy
        }
        
        return total_loss, losses_dict, metrics_dict
    
    def predict(self, high_freq, low_freq, prototypes):
        """
        Predict classes using precomputed prototypes.
        Paper Section 3.4.1: "global prototypes computed solely from source data"
        """
        with torch.no_grad():
            # Encode input
            embeddings = self.encoder(high_freq, low_freq)
            
            # Predict using prototypes
            predictions, probabilities = self.proto_head.predict(embeddings, prototypes)
        
        return predictions, probabilities
    
    def compute_global_prototypes(self, high_freq, low_freq, labels):
        """
        Compute global prototypes from source training data.
        Paper Section 3.4.1
        """
        with torch.no_grad():
            # Encode all data
            embeddings = self.encoder(high_freq, low_freq)
            
            # Compute prototypes
            prototypes = self.proto_head.compute_prototypes(embeddings, labels)
        
        return prototypes


class FrameworkWrapper:
    """Wrapper for training and evaluation of Proto+DANN framework."""
    
    def __init__(self, config, device='cuda'):
        self.config = config
        self.device = device
        
        # Create model
        self.model = PrototypicalDANNFramework(config).to(device)
        
        # Optimizer (Section 3.4.1: Adam)
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=config['training']['lr'],
            weight_decay=config['training']['weight_decay']
        )
        
        # Learning rate scheduler (Section 3.4.1: cosine decay)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=config['training']['max_epochs'],
            eta_min=config['training']['lr_min']
        )
        
        # Global prototypes (computed from source training set)
        self.global_prototypes = None
    
    def train_epoch(self, train_loader):
        """Train for one epoch with episodic sampling."""
        self.model.train()
        
        total_loss = 0.0
        total_metrics = {}
        n_episodes = 0
        
        for episode_data in train_loader:
            # Move data to device
            episode_data = {k: v.to(self.device) if torch.is_tensor(v) else v 
                          for k, v in episode_data.items()}
            
            # Forward pass
            loss, losses_dict, metrics_dict = self.model.forward_episode(
                support_high_freq=episode_data['support_high_freq'],
                support_low_freq=episode_data['support_low_freq'],
                support_labels=episode_data['support_labels'],
                query_high_freq=episode_data['query_high_freq'],
                query_low_freq=episode_data['query_low_freq'],
                query_labels=episode_data['query_labels'],
                target_high_freq=episode_data.get('target_high_freq'),
                target_low_freq=episode_data.get('target_low_freq')
            )
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            # Accumulate metrics
            total_loss += losses_dict['total_loss']
            for k, v in metrics_dict.items():
                if k not in total_metrics:
                    total_metrics[k] = 0.0
                total_metrics[k] += v
            
            n_episodes += 1
        
        # Average metrics
        avg_loss = total_loss / n_episodes
        avg_metrics = {k: v / n_episodes for k, v in total_metrics.items()}
        
        return avg_loss, avg_metrics
    
    def validate(self, val_loader):
        """Validate using global prototypes."""
        self.model.eval()
        
        all_predictions = []
        all_labels = []
        all_probabilities = []
        
        with torch.no_grad():
            for batch in val_loader:
                # Move to device
                high_freq = batch['high_freq'].to(self.device)
                low_freq = batch['low_freq'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                # Predict
                predictions, probabilities = self.model.predict(
                    high_freq, low_freq, self.global_prototypes
                )
                
                all_predictions.append(predictions.cpu())
                all_labels.append(labels.cpu())
                all_probabilities.append(probabilities.cpu())
        
        # Concatenate all batches
        all_predictions = torch.cat(all_predictions)
        all_labels = torch.cat(all_labels)
        all_probabilities = torch.cat(all_probabilities)
        
        # Compute metrics
        metrics = self._compute_metrics(all_predictions, all_labels, all_probabilities)
        
        return metrics
    
    def _compute_metrics(self, predictions, labels, probabilities):
        """Compute evaluation metrics."""
        from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
        
        # Convert to numpy
        predictions = predictions.numpy()
        labels = labels.numpy()
        probabilities = probabilities.numpy()
        
        # Compute metrics
        metrics = {
            'macro_f1': f1_score(labels, predictions, average='macro'),
            'precision': precision_score(labels, predictions, average='macro'),
            'recall': recall_score(labels, predictions, average='macro'),
            'accuracy': (predictions == labels).mean()
        }
        
        # Per-class F1
        per_class_f1 = f1_score(labels, predictions, average=None)
        for i, f1 in enumerate(per_class_f1):
            metrics[f'f1_class_{i}'] = f1
        
        # AUC (one-vs-rest)
        try:
            auc = roc_auc_score(labels, probabilities, average='macro', multi_class='ovr')
            metrics['auc'] = auc
        except:
            pass
        
        return metrics
    
    def save_checkpoint(self, path, epoch, best_metric):
        """Save model checkpoint."""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'global_prototypes': self.global_prototypes,
            'best_metric': best_metric,
            'config': self.config
        }
        torch.save(checkpoint, path)
    
    def load_checkpoint(self, path):
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.global_prototypes = checkpoint['global_prototypes']
        
        return checkpoint['epoch'], checkpoint['best_metric']


if __name__ == "__main__":
    """
    Test the complete framework
    """
    import yaml
    
    # Load config
    with open('../configs/proto_dann.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    # Create framework
    framework = PrototypicalDANNFramework(config)
    
    print("Framework created successfully")
    print(f"  Encoder embedding dim: {framework.encoder.embedding_dim}")
    print(f"  Proto N-way: {framework.proto_head.n_way}")
    print(f"  Proto K-shot: {framework.proto_head.k_shot}")
    print(f"  DANN GRL lambda: {framework.dann_head.grl_lambda}")
    
    # Test forward pass
    n_support = 15  # 3 * 5
    n_query = 45    # 3 * 15
    n_target = 32
    seq_len = 12
    high_freq_dim = 3
    low_freq_dim = 5
    
    support_high_freq = torch.randn(n_support, seq_len, high_freq_dim)
    support_low_freq = torch.randn(n_support, low_freq_dim)
    support_labels = torch.tensor([0]*5 + [1]*5 + [2]*5)
    
    query_high_freq = torch.randn(n_query, seq_len, high_freq_dim)
    query_low_freq = torch.randn(n_query, low_freq_dim)
    query_labels = torch.tensor([0]*15 + [1]*15 + [2]*15)
    
    target_high_freq = torch.randn(n_target, seq_len, high_freq_dim)
    target_low_freq = torch.randn(n_target, low_freq_dim)
    
    loss, losses_dict, metrics_dict = framework.forward_episode(
        support_high_freq, support_low_freq, support_labels,
        query_high_freq, query_low_freq, query_labels,
        target_high_freq, target_low_freq
    )
    
    print(f"\nForward pass successful")
    print(f"  Total loss: {losses_dict['total_loss']:.4f}")
    print(f"  Proto loss: {losses_dict['proto_loss']:.4f}")
    print(f"  DANN loss: {losses_dict['dann_loss']:.4f}")
    print(f"  L1 reg: {losses_dict['l1_reg']:.6f}")
    print(f"  Accuracy: {metrics_dict['accuracy']:.4f}")
    
    print("\nFramework test passed")
