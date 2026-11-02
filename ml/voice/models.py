import torch
import torch.nn as nn
import torchvision.models as models
from transformers import AutoModel, AutoTokenizer


class AcousticCNN(nn.Module):
    """ResNet18 backbone adapted for single-channel log-mel spectrograms."""

    def __init__(self, embedding_dim=512):
        super().__init__()
        self.backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

        # Spectrograms are 1-channel; ResNet18's stem expects 3, so replace it.
        self.backbone.conv1 = nn.Conv2d(
            in_channels=1,
            out_channels=64,
            kernel_size=7,
            stride=2,
            padding=3,
            bias=False,
        )

        num_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()
        self.projection = nn.Linear(num_features, embedding_dim)

    def forward(self, x):
        # x: [batch_size, 1, n_mels, time_steps]
        features = self.backbone(x)
        return self.projection(features)


class LinguisticTransformer(nn.Module):
    """DistilBERT encoder producing a mean-pooled sentence embedding."""

    def __init__(self, model_name="distilbert-base-uncased", embedding_dim=768):
        super().__init__()
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.transformer = AutoModel.from_pretrained(model_name)
        self.projection = nn.Linear(self.transformer.config.hidden_size, embedding_dim)

    def forward(self, text_list, device="cpu"):
        encoded = self.tokenizer(
            text_list,
            padding=True,
            truncation=True,
            max_length=256,
            return_tensors="pt",
        ).to(device)

        outputs = self.transformer(**encoded)
        token_embeddings = outputs.last_hidden_state
        attention_mask = encoded["attention_mask"].unsqueeze(-1)

        summed = torch.sum(token_embeddings * attention_mask, dim=1)
        counts = torch.clamp(attention_mask.sum(dim=1), min=1e-9)
        sentence_embeddings = summed / counts

        return self.projection(sentence_embeddings)
