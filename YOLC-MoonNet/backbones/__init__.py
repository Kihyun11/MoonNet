#from .vit import ViT
from .hrnet_with_serial_attn import HRNetWithAltAttn  # 1 + tanh gates
from .hrnet_with_serial_attn_org import HRNetWithAltAttn_org  # sigmoid gates

#__all__ = ['ViT', 'HRNetWithAltAttn', 'HRNetWithAltAttn_org']
__all__ = ['HRNetWithAltAttn', 'HRNetWithAltAttn_org']
