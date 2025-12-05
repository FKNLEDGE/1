"""
Prototypical Network Head for CD-SED
Paper Section 3.3.2: Prototypical Head

Implements:
- Prototype computation (Eq. 1)
- Distance-based classification (Eq. 2)
- Softmax probabilities (Eq. 3)
- Prototypical cross-entropy loss (Eq. 4)
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class PrototypicalHead(nn.Module):
    """
    Prototypical Network head for sparse event detection.
    Paper Section 3.3.2
    """
    
    def __init__(self, embedding_dim, n_way=3, k_shot=5, q_query=15, 
                 distance_metric='euclidean', temperature=1.0):
        super(PrototypicalHead, self).__init__()
        
        self.embedding_dim = embedding_dim
        self.n_way = n_way  # Number of classes (Background, Fertilization, Irrigation)
        self.k_shot = k_shot  # Support samples per class
        self.q_query = q_query  # Query samples per class
        self.distance_metric = distance_metric
        self.temperature = temperature
        
    def compute_prototypes(self, support_embeddings, support_labels):
        """
        Compute class prototypes from support set.
        Paper Eq. 1
        """
        prototypes = []
        
        for c in range(self.n_way):
            # Get all support samples for class c
            class_mask = (support_labels == c)
            class_embeddings = support_embeddings[class_mask]  # (k_shot, embedding_dim)
            
            # Average to form prototype (Eq. 1)
            prototype_c = class_embeddings.mean(dim=0)  # (embedding_dim,)
            prototypes.append(prototype_c)
        
        prototypes = torch.stack(prototypes, dim=0)  # (n_way, embedding_dim)
        
        return prototypes
    
    def compute_distances(self, query_embeddings, prototypes):
        """
        Compute negative squared Euclidean distance.
        Paper Eq. 2
        """
        n_query = query_embeddings.size(0)
        n_way = prototypes.size(0)

        # Compute pairwise distances via broadcasting
        query_expanded = query_embeddings.unsqueeze(1).expand(n_query, n_way, -1)
        proto_expanded = prototypes.unsqueeze(0).expand(n_query, n_way, -1)

        squared_dist = torch.sum((query_expanded - proto_expanded) ** 2, dim=2)
        
        # Return negative distance (Eq. 2)
        distances = -squared_dist
        
        return distances
    
    def compute_probabilities(self, distances):
        """Compute class probabilities using softmax. Paper Eq. 3"""
        logits = distances / self.temperature
        probabilities = F.softmax(logits, dim=1)
        return probabilities
    
    def compute_loss(self, probabilities, query_labels):
        """Compute prototypical cross-entropy loss. Paper Eq. 4"""
        log_probs = torch.log(probabilities + 1e-10)
        loss = F.nll_loss(log_probs, query_labels)
        return loss
    
    def forward(self, support_embeddings, support_labels,
                query_embeddings, query_labels=None):
        """Forward pass for prototypical network."""
        prototypes = self.compute_prototypes(support_embeddings, support_labels)
        distances = self.compute_distances(query_embeddings, prototypes)
        probabilities = self.compute_probabilities(distances)

        if query_labels is not None:
            loss = self.compute_loss(probabilities, query_labels)
            return loss, probabilities
        else:
            return probabilities
    
    def predict(self, query_embeddings, prototypes):
        """Predict classes using precomputed prototypes."""
        distances = self.compute_distances(query_embeddings, prototypes)
        probabilities = self.compute_probabilities(distances)
        predictions = torch.argmax(probabilities, dim=1)
        return predictions, probabilities


class EpisodicSampler:
    """
    Sampler for creating N-way K-shot episodes with class balancing.
    Paper Section 3.4.1
    """
    
    def __init__(self, labels, n_way, k_shot, q_query):
        if isinstance(labels, np.ndarray):
            labels = torch.from_numpy(labels).long()
        elif not isinstance(labels, torch.Tensor):
            labels = torch.tensor(labels, dtype=torch.long)

        self.labels = labels
        self.n_way = n_way
        self.k_shot = k_shot
        self.q_query = q_query

        self.class_indices = {}
        for c in range(n_way):
            self.class_indices[c] = torch.where(labels == c)[0]
    
    def sample_episode(self):
        """Sample one episode: N classes, K support + Q query per class."""
        support_indices = []
        query_indices = []
        support_labels = []
        query_labels = []
        
        for c in range(self.n_way):
            class_idx = self.class_indices[c]
            n_available = len(class_idx)

            # Sample support and query sets
            sampled_idx = torch.randint(0, n_available, (self.k_shot + self.q_query,))
            selected = class_idx[sampled_idx]

            support_indices.append(selected[:self.k_shot])
            query_indices.append(selected[self.k_shot:])

            support_labels.extend([c] * self.k_shot)
            query_labels.extend([c] * self.q_query)

        support_indices = torch.cat(support_indices)
        query_indices = torch.cat(query_indices)
        support_labels = torch.tensor(support_labels)
        query_labels = torch.tensor(query_labels)
        
        return support_indices, query_indices, support_labels, query_labels


if __name__ == "__main__":
    """
    Test the prototypical head
    """
    # Parameters from paper
    embedding_dim = 128
    n_way = 3
    k_shot = 5
    q_query = 15
    
    # Create prototypical head
    proto_head = PrototypicalHead(
        embedding_dim=embedding_dim,
        n_way=n_way,
        k_shot=k_shot,
        q_query=q_query
    )
    
    # Dummy episode
    n_support = n_way * k_shot  # 3 * 5 = 15
    n_query = n_way * q_query   # 3 * 15 = 45
    
    support_embeddings = torch.randn(n_support, embedding_dim)
    support_labels = torch.tensor([0]*k_shot + [1]*k_shot + [2]*k_shot)
    
    query_embeddings = torch.randn(n_query, embedding_dim)
    query_labels = torch.tensor([0]*q_query + [1]*q_query + [2]*q_query)
    
    # Forward pass
    loss, probabilities = proto_head(
        support_embeddings, support_labels,
        query_embeddings, query_labels
    )
    
    print(f"Support embeddings shape: {support_embeddings.shape}")
    print(f"Query embeddings shape: {query_embeddings.shape}")
    print(f"Prototypical loss: {loss.item():.4f}")
    print(f"Probabilities shape: {probabilities.shape}")
    print(f"Expected: ({n_query}, {n_way})")
    
    assert probabilities.shape == (n_query, n_way), "Output shape mismatch!"
    print("Prototypical head test passed")
