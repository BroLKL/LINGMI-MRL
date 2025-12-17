import torch
import torch.nn as nn
from typing import Dict, List
import torch.nn.functional as F
from networks.resnet_encoder import ResnetEncoder
from networks.swin_transformer import SwinTransformer
from networks.layers import convbn
from pytorch_dcsaunet.encoder import CSA
from pytorch_dcsaunet.lklattention import nchwAttentionLePE, AttentionLePE, get_act_fn, EffectiveSELayer
csa_block = CSA()


class Up(nn.Module):
    """Upscaling"""

    def __init__(self):
        super().__init__()

        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        # input is CHW

        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]

        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])

        x = torch.cat([x2, x1], dim=1)
        return x


class PFC(nn.Module):
    def __init__(self, channels, kernel_size=7):
        super(PFC, self).__init__()
        self.input_layer = nn.Sequential(
            nn.Conv2d(64, channels, kernel_size, padding=kernel_size // 2),
            # nn.Conv2d(3, channels, kernel_size=3, padding= 1),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(channels))
        self.depthwise = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size, groups=channels, padding=kernel_size // 2),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(channels))
        self.pointwise = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(channels))

    def forward(self, x):
        x = self.input_layer(x)
        residual = x
        x = self.depthwise(x)
        x += residual
        x = self.pointwise(x)
        return x



class SpatialAttention(nn.Module):
    """
    Ozyoruk, K. B. et al. EndoSLAM dataset and an unsupervised monocular visual odometry and depth estimation approach for endoscopic videos. Med. Image Anal. 71, (2021).
    """

    def __init__(self, input_plane: int = 32, kernel_size: int = 3):

        super(SpatialAttention, self).__init__()

        # assert kernel_size in (3, 7), 'kernel size must be 3 or 7'
        padding = kernel_size // 2
        self.conv1 = nn.Conv2d(input_plane, 4, kernel_size, padding=padding, bias=False)
        self.maxpool = nn.MaxPool2d(4, stride=4)
        self.relu = nn.LeakyReLU(inplace=True)

        self.conv2 = nn.Conv2d(4, 4, kernel_size, padding=padding, bias=False)
        self.softmax = nn.Softmax(dim=1)

        self.conv3 = nn.Conv2d(4, input_plane, kernel_size, padding=padding, bias=False)
        self.upsample = nn.Upsample(scale_factor=4)


    def forward(self, input: torch.Tensor):
        # input layer
        x = self.conv1(input)
        x = self.maxpool(x)
        # attention score
        s = torch.matmul(x, x.transpose(-2, -1).contiguous())
        s = self.relu(s)
        s = self.conv2(s)
        # attention weight
        w = self.softmax(s)
        z = torch.matmul(w, x)
        # output layer
        z = self.conv3(z)
        z = self.upsample(z)
        # residual output
        return z + input


class ResnetAttentionEncoder(ResnetEncoder):

    def __init__(self, *args, **kwargs):
        super(ResnetAttentionEncoder, self).__init__(*args, **kwargs)
        if hasattr(kwargs, "kernel_size"):
            kernel = kwargs['kernel_size']
        else:
            kernel = 3
        self.SAB = SpatialAttention(self.num_ch_enc[1], kernel_size=kernel)
        # print(self.num_ch_enc[1],'numchcccccccccccccccccccc')
        self.pfc = PFC(64)
        self.nch64 =nchwAttentionLePE(64)
        # self.nch128 = nchwAttentionLePE(128)
        # self.nch256 = nchwAttentionLePE(256)
        # self.nch512 = nchwAttentionLePE(512)
        img_channels = 3
        n_classes = 1
        self.img_channels = img_channels
        self.n_classes = n_classes
        self.maxpool = nn.MaxPool2d(kernel_size=2)
        self.out_conv = nn.Conv2d(64, n_classes, kernel_size=1, stride=1, padding=0)
        self.up_conv1 = Up()
        self.up_conv2 = Up()
        self.up_conv3 = Up()
        self.up_conv4 = Up()
        self.down1 = csa_block.layer1
        self.down2 = csa_block.layer2
        self.down3 = csa_block.layer3
        self.down4 = csa_block.layer4
        self.up1 = csa_block.layer5
        self.up2 = csa_block.layer6
        self.up3 = csa_block.layer7
        self.up4 = csa_block.layer8
        self.ese64 = EffectiveSELayer(channels=64, act='relu')
        self.ese128 = EffectiveSELayer(channels=128, act='relu')
        self.ese256 = EffectiveSELayer(channels=256, act='relu')
        self.ese512 = EffectiveSELayer(channels=512, act='relu')

    def forward(self, input_image):
        if self.training:
            return self.forward_train(input_image)
        else:
            return self.forward_test(input_image)

    def forward_train(self, input_image):
        dbg = 1

        features: Dict[int, torch.Tensor] = {}
        x = input_image
        if dbg == 1:
            print(x.shape,'ooooooooooooooo')
        x = self.encoder.relu(self.encoder.bn1(self.encoder.conv1(x)))
        if dbg == 1:
            print(x.shape,'xxxxxxxxxxxxxxxxxxxx')

        # x0 = self.nch64(x)
        x = self.SAB(x)
        if dbg == 1:
            print(x.shape, 'xxxxxxxxxxxxxxxxxxSABBBBBBBBBBBBBBBBBBBBBB')

        x1 = self.pfc(x)
        if dbg == 1:
            print(x1.shape, 'x11111111111111111111111111111111')
        x2 = self.maxpool(x1)
        if dbg == 1:
            print(x2.shape,'x42222222222xxxxxxxxxxxxxxxxxxxxxxx4')
        # x2 = self.ese64(x2)

        # x2 = self.nch64(x2)

        x3 = self.down1(x2)
        if dbg == 1:
            print(x3.shape, 'x3333333333333333333333333333333311111111')
        x3 = self.ese128(x3)
        if dbg == 1:
            print(x3.shape, 'x33333333333333333333333333333333222222222222')
        x4 = self.maxpool(x3)
        if dbg == 1:
            print(x4.shape,'x44444444444444444444')

        # x4 = self.nch128(x4)

        x5 = self.down2(x4)
        x5 = self.ese256(x5)
        x6 = self.maxpool(x5)
        if dbg == 1:
            print(x6.shape,'x666666xxxxxxxxxxxxxxxxxxx4')


        # x6 =  self.nch256(x6)

        x7 = self.down3(x6)
        x7 = self.ese512(x7)
        x8 = self.maxpool(x7)
        if dbg == 1:
            print(x8.shape,'888888888888888888888888888888888888')
        # x8 = self.nch512(x8)


        # x9 = self.down4(x8)
        #
        # x10 = self.up_conv1(x9, x7)
        #
        # x11 = self.up1(x10)
        #
        # x12 = self.up_conv2(x11, x5)
        # x13 = self.up2(x12)
        #
        # x14 = self.up_conv3(x13, x3)
        # x15 = self.up3(x14)
        #
        # x16 = self.up_conv4(x15, x1)
        # x17 = self.up4(x16)
        # print(x17.shape,'x17x17777777777777777777777')

        # x18 = self.out_conv(x17)




        # features[0] = x17
        # if dbg == 1:
        #     print(features[0].shape,'00000000000000000000')
        # features[1] = self.encoder.layer1(self.encoder.maxpool(x17))
        # if dbg == 1:
        #     print(features[1].shape,'111111111111111111114')
        # features[2] = self.encoder.layer2(features[1])
        # if dbg == 1:
        #     print(features[2].shape,'x22222222222222222222224')
        # features[3] = self.encoder.layer3(features[2])
        # if dbg == 1:
        #     print(features[3].shape,'x43333333333333333333333333')
        # features[4] = self.encoder.layer4(features[3])
        # if dbg == 1:
        #     print(features[4].shape,'444444444444444444444444444')
        features[0] = x
        features[1] = x2
        features[2] = x4
        features[3] = x6
        features[4] = x8
        return features

    def forward_test(self, input_image):
        features: List[torch.Tensor] = []
        x = input_image
        x = self.encoder.relu(self.encoder.bn1(self.encoder.conv1(x)))
        x0 = self.SAB(x)

        # x0 = self.nch64(x)
        x1 = self.pfc(x0)
        x2 = self.maxpool(x1)
        # x2 = self.nch64(x2)


        x3 = self.down1(x2)
        x3 = self.ese128(x3)
        x4 = self.maxpool(x3)
        # x4 = self.nch128(x4)

        x5 = self.down2(x4)
        x5 = self.ese256(x5)
        x6 = self.maxpool(x5)
        # x6 =  self.nch256(x6)

        x7 = self.down3(x6)
        x7 = self.ese512(x7)
        x8 = self.maxpool(x7)
        # x8 = self.nch512(x8)

        # x9 = self.down4(x8)
        #
        # x10 = self.up_conv1(x9, x7)
        #
        # x11 = self.up1(x10)
        #
        # x12 = self.up_conv2(x11, x5)
        # x13 = self.up2(x12)
        #
        # x14 = self.up_conv3(x13, x3)
        # x15 = self.up3(x14)
        #
        # x16 = self.up_conv4(x15, x1)
        # x17 = self.up4(x16)
        #
        # x18 = self.out_conv(x17)
        # features.append(x17)
        # features.append(self.encoder.layer1(self.encoder.maxpool(x17)))
        # features.append(self.encoder.layer2(features[1]))
        # features.append(self.encoder.layer3(features[2]))
        # features.append(self.encoder.layer4(features[3]))
        features.append(x)
        features.append(x2)
        features.append(x4)
        features.append(x6)
        features.append(x8)

        return features



class DepthDecoder(nn.Module):
    def __init__(self, num_ch_enc, scales=[0, 1, 2, 3],
                 num_output_channels=1,
                 use_skips=True):
        super(DepthDecoder, self).__init__()

        self.num_output_channels = num_output_channels
        self.upsample_mode = 'nearest'
        if isinstance(use_skips, bool):
            self.use_skips = [0, 1, 2, 3, 4]
        else:
            self.use_skips = use_skips

        enc_n = len(num_ch_enc)
        num_ch_enc = tuple(num_ch_enc)
        num_ch_dec = (16, 32, 64, 128, 256)

        self.decoder = nn.ModuleList()
        for l in range(4, -1, -1):
            # transformer少一层
            if enc_n == 4:
                i = l-1
            else:
                i=l

            layer = nn.ModuleDict()
            # upconv_0
            num_ch_in = num_ch_enc[-1] if l == 4 else num_ch_dec[l + 1]
            num_ch_out = num_ch_dec[l]
            layer["upconv_0"] = convbn(int(num_ch_in), num_ch_out, kernel=3)

            # upconv_1
            if l in self.use_skips:
                num_ch_in = num_ch_dec[l]
                if i > 0:
                    num_ch_in += num_ch_enc[i-1]
                num_ch_out = num_ch_dec[l]
                layer["upconv_1"] = convbn(int(num_ch_in), num_ch_out, kernel=3)
            else:
                layer["upconv_1"] = nn.Identity()

            # Disparity conv
            if l in scales:
                layer["dispconv"] = nn.Conv2d(
                    num_ch_dec[l], self.num_output_channels, kernel_size=3,
                    stride=1, padding=1, bias=False, padding_mode='reflect')
            else:
                layer["dispconv"] = nn.Identity()
            # Add layer to decoder
            self.decoder.append(layer)

    def forward(self, input_features, scales: List[int] = None):
        if self.training:
            return self.forward_train(input_features, scales)
        else:
            return self.forward_test(input_features,scales)

    def forward_train(self, input_features: Dict[int, torch.Tensor], scales: List[int] = None):

        scales = [-1] if scales is None else scales
        # outputs: Dict[int, torch.Tensor] = {}
        outputs : torch.tensor = None
        feature_n = len(input_features)

        x = input_features[feature_n-1]
        for j, layer in enumerate(self.decoder):

            i: int = feature_n-1 - j
            x = layer["upconv_0"](x)
            x = F.interpolate(x, scale_factor=2.0, mode=self.upsample_mode)  # upsample

            if i-1 in input_features.keys():
                x = torch.cat((x, input_features[i - 1]), 1)
            x = layer["upconv_1"](x)

            if i in scales:
                outputs = torch.sigmoid(layer["dispconv"](x))

        return outputs

    def forward_test(self, input_features: List[torch.Tensor], scales: List[int] = None):
        # assert(len(input_features) == 4)
        output = None
        feature_n = len(input_features)
        x = input_features[feature_n-1]
        for j, layer in enumerate(self.decoder):
            i: int = feature_n-1 - j
            x = layer["upconv_0"](x)
            x = F.interpolate(x, scale_factor=2.0, mode=self.upsample_mode)  # upsample
            if i - 1 >= 0 and i - 1 < feature_n:
                x = torch.cat((x, input_features[i - 1]), 1)
            x = layer["upconv_1"](x)
            if i in scales:
                output = torch.sigmoid(layer["dispconv"](x))
        return output




#
# class ResnetAttentionEncoder(ResnetEncoder):
#
#     def __init__(self, *args, **kwargs):
#         super(ResnetAttentionEncoder, self).__init__(*args, **kwargs)
#         if hasattr(kwargs, "kernel_size"):
#             kernel = kwargs['kernel_size']
#         else:
#             kernel = 3
#         self.SAB = SpatialAttention(self.num_ch_enc[1], kernel_size=kernel)
#         self.pfc = PFC(64)
#         self.nch64 =nchwAttentionLePE(64)
#         # self.nch128 = nchwAttentionLePE(128)
#         # self.nch256 = nchwAttentionLePE(256)
#         # self.nch512 = nchwAttentionLePE(512)
#         img_channels = 3
#         n_classes = 1
#         self.img_channels = img_channels
#         self.n_classes = n_classes
#         self.maxpool = nn.MaxPool2d(kernel_size=2)
#         self.out_conv = nn.Conv2d(64, n_classes, kernel_size=1, stride=1, padding=0)
#         self.up_conv1 = Up()
#         self.up_conv2 = Up()
#         self.up_conv3 = Up()
#         self.up_conv4 = Up()
#         self.down1 = csa_block.layer1
#         self.down2 = csa_block.layer2
#         self.down3 = csa_block.layer3
#         self.down4 = csa_block.layer4
#         self.up1 = csa_block.layer5
#         self.up2 = csa_block.layer6
#         self.up3 = csa_block.layer7
#         self.up4 = csa_block.layer8
#         self.ese64 = EffectiveSELayer(channels=64, act='relu')
#         self.ese128 = EffectiveSELayer(channels=128, act='relu')
#         self.ese256 = EffectiveSELayer(channels=256, act='relu')
#         self.ese512 = EffectiveSELayer(channels=512, act='relu')
#
#     def forward(self, input_image):
#         if self.training:
#             return self.forward_train(input_image)
#         else:
#             return self.forward_test(input_image)
#
#     def forward_train(self, input_image):
#         dbg = 0
#
#         features: Dict[int, torch.Tensor] = {}
#         featurescsa: Dict[int, torch.Tensor] = {}
#         x = input_image
#         x = self.encoder.relu(self.encoder.bn1(self.encoder.conv1(x)))
#         # x0 = self.nch64(x)
#         # x0 = self.SAB(x)
#         if dbg == 1:
#             print(x.shape,'x44x0000000000000000000000000004444')
#
#         x1 = self.pfc(x)
#         x2 = self.maxpool(x1)
#         if dbg == 1:
#             print(x2.shape,'x42222222222xxxxxxxxxxxxxxxxxxxxxxx4')
#         # x2 = self.ese64(x2)
#
#         # x2 = self.nch64(x2)
#
#         x3 = self.down1(x2)
#         x3 = self.ese128(x3)
#         x4 = self.maxpool(x3)
#         if dbg == 1:
#             print(x4.shape,'x44444444444444444444')
#
#         # x4 = self.nch128(x4)
#
#         x5 = self.down2(x4)
#         x5 = self.ese256(x5)
#         x6 = self.maxpool(x5)
#         if dbg == 1:
#             print(x6.shape,'x666666xxxxxxxxxxxxxxxxxxx4')
#
#
#         # x6 =  self.nch256(x6)
#
#         x7 = self.down3(x6)
#         x7 = self.ese512(x7)
#         x8 = self.maxpool(x7)
#         if dbg == 1:
#             print(x8.shape,'888888888888888888888888888888888888')
#         # x8 = self.nch512(x8)
#
#
#         # x9 = self.down4(x8)
#         #
#         # x10 = self.up_conv1(x9, x7)
#         #
#         # x11 = self.up1(x10)
#         #
#         # x12 = self.up_conv2(x11, x5)
#         # x13 = self.up2(x12)
#         #
#         # x14 = self.up_conv3(x13, x3)
#         # x15 = self.up3(x14)
#         #
#         # x16 = self.up_conv4(x15, x1)
#         # x17 = self.up4(x16)
#         # print(x17.shape,'x17x17777777777777777777777')
#
#         # x18 = self.out_conv(x17)
#
#
#
#
#         # features[0] = x17
#         # if dbg == 1:
#         #     print(features[0].shape,'00000000000000000000')
#         # features[1] = self.encoder.layer1(self.encoder.maxpool(x17))
#         # if dbg == 1:
#         #     print(features[1].shape,'111111111111111111114')
#         # features[2] = self.encoder.layer2(features[1])
#         # if dbg == 1:
#         #     print(features[2].shape,'x22222222222222222222224')
#         # features[3] = self.encoder.layer3(features[2])
#         # if dbg == 1:
#         #     print(features[3].shape,'x43333333333333333333333333')
#         # features[4] = self.encoder.layer4(features[3])
#         # if dbg == 1:
#         #     print(features[4].shape,'444444444444444444444444444')
#         features[0] = x
#         features[1] = x2
#         features[2] = x4
#         features[3] = x6
#         features[4] = x8
#         featurescsa[0] = x1
#         featurescsa[1] = x3
#         featurescsa[2] = x5
#         featurescsa[3] = x7
#         return features,featurescsa
#
#     def forward_test(self, input_image):
#         features: List[torch.Tensor] = []
#         featurescsa: List[torch.Tensor] = []
#         x = input_image
#         x = self.encoder.relu(self.encoder.bn1(self.encoder.conv1(x)))
#         x0=x
#         # x0 = self.SAB(x)
#
#         # x0 = self.nch64(x)
#         x1 = self.pfc(x0)
#         x2 = self.maxpool(x1)
#         # x2 = self.nch64(x2)
#
#
#         x3 = self.down1(x2)
#         x3 = self.ese128(x3)
#         x4 = self.maxpool(x3)
#         # x4 = self.nch128(x4)
#
#         x5 = self.down2(x4)
#         x5 = self.ese256(x5)
#         x6 = self.maxpool(x5)
#         # x6 =  self.nch256(x6)
#
#         x7 = self.down3(x6)
#         x7 = self.ese512(x7)
#         x8 = self.maxpool(x7)
#         # x8 = self.nch512(x8)
#
#         # x9 = self.down4(x8)
#         #
#         # x10 = self.up_conv1(x9, x7)
#         #
#         # x11 = self.up1(x10)
#         #
#         # x12 = self.up_conv2(x11, x5)
#         # x13 = self.up2(x12)
#         #
#         # x14 = self.up_conv3(x13, x3)
#         # x15 = self.up3(x14)
#         #
#         # x16 = self.up_conv4(x15, x1)
#         # x17 = self.up4(x16)
#         #
#         # x18 = self.out_conv(x17)
#         # features.append(x17)
#         # features.append(self.encoder.layer1(self.encoder.maxpool(x17)))
#         # features.append(self.encoder.layer2(features[1]))
#         # features.append(self.encoder.layer3(features[2]))
#         # features.append(self.encoder.layer4(features[3]))
#         features.append(x)
#         features.append(x2)
#         features.append(x4)
#         features.append(x6)
#         features.append(x8)
#         featurescsa.append(x1)
#         featurescsa.append(x3)
#         featurescsa.append(x5)
#         featurescsa.append(x7)
#         return features,featurescsa
#
#
#
# class DepthDecoder(nn.Module):
#     def __init__(self, num_ch_enc, scales=[0, 1, 2, 3],
#                  num_output_channels=1,
#                  use_skips=True):
#         super(DepthDecoder, self).__init__()
#
#         self.num_output_channels = num_output_channels
#         self.upsample_mode = 'nearest'
#         self.up_conv1 = Up()
#         self.up_conv2 = Up()
#         self.up_conv3 = Up()
#         self.up_conv4 = Up()
#         self.up1 = csa_block.layer5
#         self.up2 = csa_block.layer6
#         self.up3 = csa_block.layer7
#         self.up4 = csa_block.layer8
#         self.down4 = csa_block.layer4
#         self.out_conv = nn.Conv2d(64, 1, kernel_size=1, stride=1, padding=0)
#         if isinstance(use_skips, bool):
#             self.use_skips = [0, 1, 2, 3, 4]
#         else:
#             self.use_skips = use_skips
#
#         enc_n = len(num_ch_enc)
#         num_ch_enc = tuple(num_ch_enc)
#         num_ch_dec = (16, 32, 64, 128, 256)
#         print(enc_n, 'blklklllllllllllbronya')
#         print(num_ch_enc, 'num_ch_encnum_ch_encnum_ch_encnum_ch_encnum_ch_encnum_ch_enc')
#
#         self.decoder = nn.ModuleList()
#
#     def forward(self, input_features,input_featurescsa, scales: List[int] = None):
#         if self.training:
#             return self.forward_train(input_features, input_featurescsa,scales)
#         else:
#             return self.forward_test(input_features,input_featurescsa,scales)
#
#     def forward_train(self, input_features: Dict[int, torch.Tensor],input_featurescsa: Dict[int, torch.Tensor], scales: List[int] = None):
#
#         scales = [-1] if scales is None else scales
#         # outputs: Dict[int, torch.Tensor] = {}
#         outputs: torch.tensor = None
#         feature_n = len(input_features)
#         feature_no = len(input_featurescsa)
#
#         x = input_features[feature_n - 1]
#         xo = input_featurescsa[feature_no - 1]
#         for j in range(6):
#             if j == 0:
#                 x = self.down4(x)
#             if j == 1:
#                 x = self.up_conv1(x, xo)
#                 x = self.up1(x)
#             if j ==2:
#                 x = self.up_conv2(x, input_featurescsa[feature_no-j])
#                 x = self.up2(x)
#             if j ==3:
#                 x = self.up_conv3(x, input_featurescsa[feature_no-j])
#                 x = self.up3(x)
#             if j ==4:
#                 x = self.up_conv4(x, input_featurescsa[feature_no-j])
#                 x = self.up4(x)
#             if j ==5:
#                 outputs = self.out_conv(x)
#                 outputs = F.interpolate(outputs, size=(320, 320), mode='bilinear', align_corners=True)
#         return outputs
#
#     def forward_test(self, input_features: List[torch.Tensor],input_featurescsa: List[torch.Tensor],scales: List[int] = None):
#         scales = [-1] if scales is None else scales
#         # outputs: Dict[int, torch.Tensor] = {}
#         outputs: torch.tensor = None
#         feature_n = len(input_features)
#         feature_no = len(input_featurescsa)
#
#         x = input_features[feature_n - 1]
#         xo = input_featurescsa[feature_no - 1]
#         for j in range(6):
#             if j == 0:
#                 x = self.down4(x)
#             if j == 1:
#                 x = self.up_conv1(x, xo)
#                 x = self.up1(x)
#             if j ==2:
#                 x = self.up_conv2(x, input_featurescsa[feature_no-j])
#                 x = self.up2(x)
#             if j ==3:
#                 x = self.up_conv3(x, input_featurescsa[feature_no-j])
#                 x = self.up3(x)
#             if j ==4:
#                 x = self.up_conv4(x, input_featurescsa[feature_no-j])
#                 x = self.up4(x)
#             if j ==5:
#                 outputs = self.out_conv(x)
#                 outputs = F.interpolate(outputs, size=(320, 320), mode='bilinear', align_corners=True)
#         return outputs
