"""
Embedding models for BERTopic.
"""
import logging
import torch
import numpy as np
from typing import List
from transformers import AutoModel, AutoTokenizer

# Configure logging
logger = logging.getLogger(__name__)

class TwitterEmbeddingModel:
    """Twitter-specific embedding model using pretrained transformers."""
    
    def __init__(self, model_name='cardiffnlp/twitter-roberta-base', device=None):
        """Initialize the embedding model.
        
        Args:
            model_name: Pretrained model name
            device: 'cuda' or 'cpu' device
        """
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.model = self.model.to(device)
        self.device = device
        logger.info(f"TwitterEmbeddingModel initialized with {model_name} on {device}")
    
    def embed(self, documents: List[str], batch_size=32) -> np.ndarray:
        """Embed documents using the model.
        
        Args:
            documents: List of documents to embed
            batch_size: Batch size for processing
            
        Returns:
            np.ndarray: Document embeddings
        """
        embeddings = []
        
        for i in range(0, len(documents), batch_size):
            batch = documents[i:i+batch_size]
            inputs = self.tokenizer(
                batch, return_tensors='pt', truncation=True,
                padding=True, max_length=128
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            with torch.no_grad():
                outputs = self.model(**inputs)
                # Get the mean pooling of the last hidden state
                batch_embeddings = outputs.last_hidden_state.mean(dim=1).cpu().numpy()
                embeddings.extend(batch_embeddings)
                
        return np.array(embeddings)

    def __call__(self, documents):
        """Make the class callable."""
        return self.embed(documents) 