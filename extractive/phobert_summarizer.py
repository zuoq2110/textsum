import torch
import torch.nn as nn
from transformers import AutoModel
import math


class PositionalEncoding(nn.Module):
    """Positional encoding for sentence positions in document"""
    
    def __init__(self, d_model: int, max_len: int = 200):
        super().__init__()
        
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, 1, d_model)
        pe[:, 0, 0::2] = torch.sin(position * div_term)
        pe[:, 0, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        """
        Args:
            x: Tensor [num_sents, batch_size, embedding_dim]
        """
        x = x + self.pe[:x.size(0)]
        return x


class InterSentenceTransformer(nn.Module):
    """Transformer to model relationships between sentences"""
    
    def __init__(self, d_model: int, nhead: int = 8, num_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        
        self.pos_encoder = PositionalEncoding(d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=False
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
    
    def forward(self, src, src_key_padding_mask=None):
        """
        Args:
            src: [num_sents, batch_size, d_model]
            src_key_padding_mask: [batch_size, num_sents] - True for padding sentences
        
        Returns:
            [num_sents, batch_size, d_model]
        """
        src = self.pos_encoder(src)
        output = self.transformer_encoder(src, src_key_padding_mask=src_key_padding_mask)
        return output


class PhoBERTSummarizer(nn.Module):
    """
    Extractive Summarization model using PhoBERT + Inter-Sentence Transformer.
    
    Architecture:
    1. PhoBERT encodes each sentence separately → CLS embeddings
    2. Inter-Sentence Transformer captures global context
    3. Binary classifier per sentence
    """
    
    def __init__(
        self,
        model_name: str = "vinai/phobert-base",
        freeze_phobert: bool = True,
        use_inter_sent_transformer: bool = True,
        inter_sent_layers: int = 2,
        inter_sent_heads: int = 8,
        dropout: float = 0.1,
        pos_weight: float = 5.0,  # For imbalanced data (positive class weight)
        extra_feature_dim: int = 0,
    ):
        super().__init__()
        
        self.freeze_phobert = freeze_phobert
        self.use_inter_sent_transformer = use_inter_sent_transformer
        self.extra_feature_dim = int(extra_feature_dim)
        
        # PhoBERT encoder
        self.phobert = AutoModel.from_pretrained(model_name)
        self.hidden_size = self.phobert.config.hidden_size
        
        # Freeze/unfreeze PhoBERT
        if freeze_phobert:
            for param in self.phobert.parameters():
                param.requires_grad = False
            print("PhoBERT weights are frozen (feature extraction mode)")
        else:
            print("PhoBERT weights will be fine-tuned")
        
        # Inter-Sentence Transformer (optional)
        if use_inter_sent_transformer:
            self.inter_sent_transformer = InterSentenceTransformer(
                d_model=self.hidden_size,
                nhead=inter_sent_heads,
                num_layers=inter_sent_layers,
                dropout=dropout
            )
            print(f"Using Inter-Sentence Transformer ({inter_sent_layers} layers, {inter_sent_heads} heads)")
        else:
            self.inter_sent_transformer = None
            print("No Inter-Sentence Transformer (independent sentence scoring)")
        
        # Classification head (có thể nối thêm vector đặc trưng ngoài PhoBERT, vd 6 chiều finance)
        self.dropout = nn.Dropout(dropout)
        clf_in = self.hidden_size + (self.extra_feature_dim if self.extra_feature_dim > 0 else 0)
        self.classifier = nn.Linear(clf_in, 1)
        
        # Loss function with class weighting for imbalanced data
        self.pos_weight = torch.tensor([pos_weight])
        self.loss_fn = nn.BCEWithLogitsLoss(pos_weight=self.pos_weight)
    
    def unfreeze_phobert(self):
        """Unfreeze PhoBERT for fine-tuning (call after initial training)"""
        for param in self.phobert.parameters():
            param.requires_grad = True
        self.freeze_phobert = False
        print("PhoBERT unfrozen - fine-tuning enabled")
    
    def forward(self, input_ids, attention_mask, sentence_mask, extra_features=None, labels=None):
        """
        Forward pass with sentence-level encoding.
        
        Args:
            input_ids: [batch_size, num_sents, max_sent_length]
            attention_mask: [batch_size, num_sents, max_sent_length]
            sentence_mask: [batch_size, num_sents] - boolean mask (True for real sentences)
            labels: [batch_size, num_sents] - binary labels (optional)
        
        Returns:
            dict with 'logits', 'loss' (if labels provided)
        """
        batch_size, num_sents, max_sent_length = input_ids.shape
        
        # Flatten to encode all sentences in batch
        # [batch_size * num_sents, max_sent_length]
        flat_input_ids = input_ids.view(-1, max_sent_length)
        flat_attention_mask = attention_mask.view(-1, max_sent_length)
        
        # Encode all sentences through PhoBERT
        # Output: [batch_size * num_sents, max_sent_length, hidden_size]
        if self.freeze_phobert:
            with torch.no_grad():
                outputs = self.phobert(
                    input_ids=flat_input_ids,
                    attention_mask=flat_attention_mask
                )
        else:
            outputs = self.phobert(
                input_ids=flat_input_ids,
                attention_mask=flat_attention_mask
            )
        
        # Extract CLS token embeddings (first token)
        # [batch_size * num_sents, hidden_size]
        cls_embeddings = outputs.last_hidden_state[:, 0, :]
        
        # Reshape back to [batch_size, num_sents, hidden_size]
        cls_embeddings = cls_embeddings.view(batch_size, num_sents, self.hidden_size)
        
        # Apply Inter-Sentence Transformer if enabled
        if self.use_inter_sent_transformer:
            # Transpose for transformer: [num_sents, batch_size, hidden_size]
            cls_embeddings = cls_embeddings.transpose(0, 1)
            
            # Create padding mask (~sentence_mask because transformer expects True for padding)
            padding_mask = ~sentence_mask  # [batch_size, num_sents]
            
            # Apply transformer
            cls_embeddings = self.inter_sent_transformer(cls_embeddings, padding_mask)
            
            # Transpose back: [batch_size, num_sents, hidden_size]
            cls_embeddings = cls_embeddings.transpose(0, 1)

        if self.extra_feature_dim > 0:
            if extra_features is None:
                extra_features = torch.zeros(
                    batch_size,
                    num_sents,
                    self.extra_feature_dim,
                    device=cls_embeddings.device,
                    dtype=cls_embeddings.dtype,
                )
            cls_embeddings = torch.cat([cls_embeddings, extra_features], dim=-1)
        
        # Classification
        cls_embeddings = self.dropout(cls_embeddings)
        logits = self.classifier(cls_embeddings).squeeze(-1)  # [batch_size, num_sents]
        
        # Prepare output
        output = {'logits': logits}
        
        # Compute loss if labels provided
        if labels is not None:
            # Move pos_weight to same device as logits
            if self.pos_weight.device != logits.device:
                self.pos_weight = self.pos_weight.to(logits.device)
                self.loss_fn = nn.BCEWithLogitsLoss(pos_weight=self.pos_weight)
            
            # Mask out padding sentences for loss computation
            # Only compute loss on real sentences
            active_loss = sentence_mask.view(-1)
            active_logits = logits.view(-1)[active_loss]
            active_labels = labels.view(-1)[active_loss].float()
            
            loss = self.loss_fn(active_logits, active_labels)
            output['loss'] = loss
        
        return output
    
    @torch.no_grad()
    def predict(self, input_ids, attention_mask, sentence_mask, extra_features=None, threshold=0.5):
        """
        Make predictions on a batch.
        
        Args:
            input_ids: [batch_size, num_sents, max_sent_length]
            attention_mask: [batch_size, num_sents, max_sent_length]
            sentence_mask: [batch_size, num_sents]
            threshold: Probability threshold for binary classification
        
        Returns:
            dict with 'probabilities', 'predictions'
        """
        self.eval()
        
        outputs = self.forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            sentence_mask=sentence_mask,
            extra_features=extra_features,
        )
        
        # Convert logits to probabilities
        probs = torch.sigmoid(outputs['logits'])  # [batch_size, num_sents]
        
        # Apply threshold
        preds = (probs > threshold).long()  # [batch_size, num_sents]
        
        # Mask out padding sentences
        preds = preds * sentence_mask.long()
        
        return {
            'probabilities': probs,
            'predictions': preds
        }


if __name__ == "__main__":
    print("Testing PhoBERTSummarizer...")
    
    # Test model initialization
    print("\n" + "="*60)
    print("Test 1: Model with frozen PhoBERT + Inter-Sentence Transformer")
    model = PhoBERTSummarizer(
        freeze_phobert=True,
        use_inter_sent_transformer=True,
        inter_sent_layers=2,
        inter_sent_heads=8
    )
    print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    
    # Test forward pass
    print("\n" + "="*60)
    print("Test 2: Forward pass")
    batch_size, num_sents, max_sent_length = 2, 10, 128
    
    dummy_input = {
        'input_ids': torch.randint(0, 1000, (batch_size, num_sents, max_sent_length)),
        'attention_mask': torch.ones(batch_size, num_sents, max_sent_length),
        'sentence_mask': torch.tensor([[True]*7 + [False]*3, [True]*5 + [False]*5]),
        'labels': torch.randint(0, 2, (batch_size, num_sents))
    }
    
    outputs = model(**dummy_input)
    print(f"Logits shape: {outputs['logits'].shape}")
    print(f"Loss: {outputs['loss'].item():.4f}")
    
    # Test prediction
    print("\n" + "="*60)
    print("Test 3: Prediction")
    pred_outputs = model.predict(
        dummy_input['input_ids'],
        dummy_input['attention_mask'],
        dummy_input['sentence_mask']
    )
    print(f"Predictions shape: {pred_outputs['predictions'].shape}")
    print(f"Sample predictions: {pred_outputs['predictions'][0][:7]}")
    print(f"Sample probabilities: {pred_outputs['probabilities'][0][:7]}")
    
    # Test unfreezing
    print("\n" + "="*60)
    print("Test 4: Unfreezing PhoBERT")
    model.unfreeze_phobert()
    print(f"Trainable parameters after unfreeze: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    
    print("\n✅ All tests passed!")
