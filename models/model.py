import torch.nn as nn
import torch.nn.functional as F
from .backbone import get_backbone
from .attention import get_geometric_processor
from .aggregation import get_aggregation


class HiGeoNetEncoder(nn.Module):
    def __init__(self, config):
        super(HiGeoNetEncoder, self).__init__()
        self.backbone = get_backbone(backbone=config.backbone)
        self.geometric_processor = get_geometric_processor(
            attention=config.attention, channel=config.num_channels
        )
        self.aggregation = get_aggregation(aggregation=config.aggregation, num_channels=config.num_channels,
                                           num_clusters=config.num_clusters, cluster_dim=config.cluster_dim)

    def forward(self, x):
        x = self.backbone(x)
        x = self.geometric_processor(x)
        x = self.aggregation(x)
        feature = F.normalize(x.flatten(1), p=2, dim=1)
        return feature, x


class HiGeoNet(nn.Module):
    def __init__(self, config):
        super(HiGeoNet, self).__init__()
        self.model = HiGeoNetEncoder(config=config)

    def forward(self, img1, img2=None):

        if img2 is not None:
            image_features1, x1 = self.model(img1)
            image_features2, x2 = self.model(img2)
            return image_features1, image_features2, x1, x2

        else:
            image_features, _ = self.model(img1)
            return image_features

