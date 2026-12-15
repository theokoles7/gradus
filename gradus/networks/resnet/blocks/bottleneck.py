"""# gradus.networks.resnet.blocks.bottleneck

Residual Neural Network bottleneck block component implementation.
"""

__all__ = ["ResNetBottleneck"]

from itertools          import count
from logging            import Logger
from typing             import Optional

from torch              import Tensor
from torch.nn           import BatchNorm2d, Conv2d, Module, ReLU
from torch.nn.init      import constant_

from gradus.utilities   import get_logger

class ResNetBottleneck(Module):
    """# Residual Neural Network Bottleneck"""

    # Initialize bottleneck ID counter.
    block_id:   count = count()

    # Declare expansion property.
    expansion:  int =   1

    def __init__(self,
        in_planes:  int,
        planes:     int,
        stride:     int =               1,
        downsample: Optional[Module] =  None
    ):
        """# Instantiate Residual Neural Network Bottleneck Block.

        ## Args:
            * in_planes     (int):              Number of input feature channels.
            * planes        (int):              Number of output feature channels produced by block 
                                                before expansion.
            * stride        (int):              Stride applied in first convolution of block. Used 
                                                for spatial downsampling. Defaults to 1.
            * downsample    (Module | None):    Module applied to identity (skip) connection when 
                                                input and output dimensions differ. Defaults to 
                                                None.
        """
        # Initialize module.
        super(ResNetBottleneck, self).__init__()

        # Downsampling is required for mismatched input/output planes...
        if (stride != 1 or in_planes != planes) and downsample is None:

            # Report invalid configuration in such a case.
            raise   ValueError(
                        """Downsampling layer must be provided when stride != 1 or when in_planes 
                        != planes"""
                    )

        # Initialize logger.
        self.__logger__:    Logger =            get_logger(f"resnet-bottleneck-{next(self.block_id)}")

        # Define layers.
        self._conv1_:       Conv2d =            Conv2d(
                                                    in_channels =   in_planes,
                                                    out_channels =  planes,
                                                    kernel_size =   1,
                                                    stride =        1,
                                                    bias =          False
                                                )
        self._conv2_:       Conv2d =            Conv2d(
                                                    in_channels =   planes,
                                                    out_channels =  planes,
                                                    kernel_size =   3,
                                                    stride =        stride,
                                                    padding =       1,
                                                    groups =        1,
                                                    dilation =      1,
                                                    bias =          False
                                                )
        self._conv3_:       Conv2d =            Conv2d(
                                                    in_channels =   planes,
                                                    out_channels =  planes * self.expansion,
                                                    kernel_size =   1,
                                                    stride =        1,
                                                    bias =          False
                                                )
        self._bn1_:         BatchNorm2d =       BatchNorm2d(num_features = planes)
        self._bn2_:         BatchNorm2d =       BatchNorm2d(num_features = planes)
        self._bn3_:         BatchNorm2d =       BatchNorm2d(num_features = planes * self.expansion)
        self._relu_:        ReLU =              ReLU(inplace = True)
        self._downsample_:  Optional[Module] =  downsample
        
        # Debug initialization.
        self.__logger__.debug(f"Initialized {self}")

    # METHODS ======================================================================================

    def forward(self,
        X:  Tensor
    ) -> Tensor:
        """# Forward Pass Through Network.

        ## Args:
            * X (Tensor):   Input tensor.

        ## Returns:
            * Tensor:   Output tensor.
        """
        # Pass through first layer.
        X_1:    Tensor =    self._relu_(self._bn1_(self._conv1_(X)))

        # Pass through second layer.
        X_2:    Tensor =    self._relu_(self._bn2_(self._conv2_(X_1)))

        # Pass through third layer.
        X_3:    Tensor =    self._bn3_(self._conv3_(X_2))

        # Perform residual skip connection (with downsampling if configured).
        X_3 +=              X if self._downsample_ is None else self._downsample_(X)

        # Final non-linearity.
        return self._relu_(X_3)
    
    def zero_init(self) -> None:
        """# Initialize Batch Normalization with Zero Weights."""
        # If batch normalization weights are not None...
        if self._bn3_.weight is not None:

            # Initialize them to zero.
            constant_(tensor = self._bn3_.weight, val = 0)