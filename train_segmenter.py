import torch
from monai.networks.nets import UNet

def get_unet():
    model = UNet(
        spatial_dims=2,
        in_channels=3,
        out_channels=1,
        channels=(16, 32, 64, 128),
        strides=(2, 2, 2),
    )
    return model

if __name__ == "__main__":
    model = get_unet()
    print("U-Net ready")