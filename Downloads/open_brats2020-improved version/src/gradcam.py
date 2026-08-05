"""Seg-Grad-CAM: a Grad-CAM variant for 3D segmentation networks.

See "BraTS ET Segmentation Improvement Plan", Step 3.

Standard Grad-CAM is built for classification (one scalar score). For a
segmentation network with a sigmoid multi-channel output, the target score is
instead the sum of the output over a chosen channel and region (Seg-Grad-CAM).
Everything else follows normal Grad-CAM: hook a conv layer, backprop that
scalar, weight the activations by the averaged gradient, ReLU, upsample.

This is a QA/debugging tool, not a training-time change -- it doesn't require
retraining and doesn't affect the batch-size fix or the ET threshold/filtering
post-processing (see src/utils.py). It's especially useful for inspecting
false positives like the artery-mislabeled-as-ET case from the paper, and for
sanity-checking the threshold/filtering choices.

Usage
-----
    model.eval()

    for name, _ in model.named_modules():
        print(name)   # locate something like 'decoder1.ConvBnRelu2.conv'

    target_layer = dict(model.named_modules())['decoder1.ConvBnRelu2.conv']
    gradcam = GradCAM3D(model, target_layer)

    volume = volume.unsqueeze(0).to(device)   # (1, 4, D, H, W)
    et_channel_idx = 0  # verify against your model's actual channel ordering (ET, TC, WT)

    # Explain the whole predicted ET region after filtering (Step 1)
    region = torch.from_numpy(et_pred_clean).float().to(device)
    cam = gradcam.generate(volume, target_channel=et_channel_idx, region_mask=region)

    # Or isolate ONE suspicious connected component to check if it's vessel-like
    suspicious_component = torch.from_numpy(component_mask).float().to(device)
    cam_component = gradcam.generate(volume, target_channel=et_channel_idx,
                                      region_mask=suspicious_component)

    show_gradcam_slice(volume[0, 0].cpu().numpy(), cam, slice_idx=77)
"""
import numpy as np
import torch
import torch.nn.functional as F


class GradCAM3D:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.activations = None
        self.gradients = None
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)

    def generate(self, input_volume, target_channel, region_mask=None):
        """
        input_volume: (1, C_in, D, H, W) tensor
        target_channel: int, index of the output channel to explain
                         (match your model's channel order, e.g. 0=ET, 1=TC, 2=WT)
        region_mask: optional (D,H,W) tensor restricting which voxels count toward
                     the target score (e.g. the predicted ET mask after filtering,
                     or a suspicious false-positive component). If None, sums the
                     whole channel.

        Notes
        -----
        - If your model applies sigmoid internally, prefer hooking pre-sigmoid
          logits if easily accessible -- probabilities near 0 or 1 saturate and
          produce weak gradients, making the CAM noisier.
        - Call model.zero_grad() between each generate() call (done here
          automatically); gradients accumulate otherwise.
        - Use region_mask to target just the false positives you're debugging
          (e.g. one connected component) rather than the whole channel -- this
          gives a much sharper, more diagnostic heatmap than explaining the
          entire ET prediction at once.
        """
        self.model.zero_grad()
        output = self.model(input_volume)          # (1, num_classes, D, H, W)
        channel_output = output[0, target_channel]  # (D, H, W)

        score = (channel_output * region_mask).sum() if region_mask is not None \
            else channel_output.sum()
        score.backward(retain_graph=True)

        weights = self.gradients.mean(dim=(2, 3, 4), keepdim=True)   # (1, C, 1, 1, 1)
        cam = F.relu((weights * self.activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=input_volume.shape[2:],
                             mode='trilinear', align_corners=False)
        cam = cam.squeeze().cpu().numpy()

        cam -= cam.min()
        if cam.max() > 0:
            cam /= cam.max()
        return cam


def show_gradcam_slice(mri_volume, cam, slice_idx, axis=2, alpha=0.45):
    """
    mri_volume: (D,H,W) numpy array, e.g. the T1Gd channel
    cam: (D,H,W) numpy array, normalized to [0,1]
    axis: which axis to slice along (0=axial-ish depending on your orientation)

    Pick 2-3 axial slices through the tumor centroid (or through the suspicious
    component's centroid) rather than trying to visualize the full 3D heatmap
    at once, in the same style as the paper's Fig. 3/4 overlays.
    """
    import matplotlib.pyplot as plt

    mri_slice = np.take(mri_volume, slice_idx, axis=axis)
    cam_slice = np.take(cam, slice_idx, axis=axis)

    fig, ax = plt.subplots(1, 2, figsize=(10, 5))
    ax[0].imshow(mri_slice, cmap='gray'); ax[0].set_title('T1Gd'); ax[0].axis('off')
    ax[1].imshow(mri_slice, cmap='gray')
    ax[1].imshow(cam_slice, cmap='jet', alpha=alpha)
    ax[1].set_title('Grad-CAM (ET)'); ax[1].axis('off')
    plt.tight_layout()
    plt.show()
