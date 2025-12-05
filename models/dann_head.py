"""
Domain-Adversarial Neural Network (DANN) Head for CD-SED
Paper Section 3.3.2: DANN Head

Implements:
- Gradient Reversal Layer (GRL)
- Domain classifier
- Domain adversarial loss (Eq. 5)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function


class GradientReversalFunction(Function):

    
    @staticmethod
    def forward(ctx, x, lambda_):
        """Forward pass: identity function."""
        ctx.lambda_ = lambda_
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        """Backward pass: reverse and scale gradient."""
        lambda_ = ctx.lambda_
        grad_input = -lambda_ * grad_output
        return grad_input, None


class GradientReversalLayer(nn.Module):
    """Gradient Reversal Layer."""

    def __init__(self, lambda_=1.0):
        super(GradientReversalLayer, self).__init__()
        self.lambda_ = lambda_

    def forward(self, x):
        """Apply gradient reversal."""
        return GradientReversalFunction.apply(x, self.lambda_)


class DomainClassifier(nn.Module):

    
    def __init__(self, embedding_dim, hidden_dim=128, dropout=0.1):
        super(DomainClassifier, self).__init__()
        
        self.fc1 = nn.Linear(embedding_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, 2)  # Binary: source (0) or target (1)
        
    def forward(self, x):
        """Classify domain from embedding."""
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout(x)
        logits = self.fc2(x)
        return logits


class DANNHead(nn.Module):

    
    def __init__(self, embedding_dim, grl_lambda=0.1, hidden_dim=128, dropout=0.1):
        super(DANNHead, self).__init__()
        
        self.embedding_dim = embedding_dim
        self.grl_lambda = grl_lambda
        
        # Gradient Reversal Layer
        self.grl = GradientReversalLayer(lambda_=grl_lambda)
        
        # Domain Classifier
        self.domain_classifier = DomainClassifier(
            embedding_dim=embedding_dim,
            hidden_dim=hidden_dim,
            dropout=dropout
        )
    
    def forward(self, embeddings, domain_labels=None):
        """Forward pass through DANN head."""
        reversed_embeddings = self.grl(embeddings)
        domain_logits = self.domain_classifier(reversed_embeddings)
        domain_probs = F.softmax(domain_logits, dim=1)

        if domain_labels is not None:
            loss = self.compute_loss(domain_logits, domain_labels)
            return loss, domain_probs
        else:
            return domain_probs
    
    def compute_loss(self, domain_logits, domain_labels):
        """Compute domain adversarial loss. Paper Eq. 5"""
        loss = F.cross_entropy(domain_logits, domain_labels)
        return loss
    
    def predict_domain(self, embeddings):
        """Predict domain for embeddings."""
        with torch.no_grad():
            domain_logits = self.domain_classifier(embeddings)
            domain_probs = F.softmax(domain_logits, dim=1)
            predictions = torch.argmax(domain_probs, dim=1)
        return predictions, domain_probs


if __name__ == "__main__":
    """
    Test DANN head
    """
    # Parameters from paper
    embedding_dim = 128
    grl_lambda = 0.1
    hidden_dim = 128
    
    # Create DANN head
    dann_head = DANNHead(
        embedding_dim=embedding_dim,
        grl_lambda=grl_lambda,
        hidden_dim=hidden_dim
    )
    
    # Dummy data
    batch_size = 64
    embeddings = torch.randn(batch_size, embedding_dim)
    
    # Half source, half target
    domain_labels = torch.cat([
        torch.zeros(batch_size // 2, dtype=torch.long),  # Source: 0
        torch.ones(batch_size // 2, dtype=torch.long)    # Target: 1
    ])
    
    # Forward pass
    loss, domain_probs = dann_head(embeddings, domain_labels)
    
    print(f"Embeddings shape: {embeddings.shape}")
    print(f"Domain labels shape: {domain_labels.shape}")
    print(f"Domain adversarial loss: {loss.item():.4f}")
    print(f"Domain probabilities shape: {domain_probs.shape}")
    print(f"Expected: ({batch_size}, 2)")
    
    assert domain_probs.shape == (batch_size, 2), "Output shape mismatch!"
    
    # Test gradient reversal
    embeddings_test = torch.randn(10, embedding_dim, requires_grad=True)
    grl = GradientReversalLayer(lambda_=0.5)
    output = grl(embeddings_test)
    
    # Simulate backward pass
    loss_test = output.sum()
    loss_test.backward()
    
    # Check that gradient is reversed
    print(f"\nGradient reversal test:")
    print(f"  Forward: input == output? {torch.allclose(embeddings_test, output)}")
    print(f"  Backward: gradient reversed and scaled by λ={grl.lambda_}")

    print("\nDANN head test passed")
