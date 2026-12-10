from torch.autograd import Function
import torch
import torch.nn as nn
import torch.nn.functional as nnf


class AdaptiveGradReverse(Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha

        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        output = grad_output.neg() * ctx.alpha

        return output, None


class SpatialTransformer(nn.Module):

    def __init__(self, size, mode='bilinear'):
        super().__init__()

        self.mode = mode

        vectors = [torch.arange(0, s) for s in size]
        grids = torch.meshgrid(vectors)
        grid = torch.stack(grids)
        grid = torch.unsqueeze(grid, 0)
        grid = grid.type(torch.cuda.FloatTensor)

        self.register_buffer('grid', grid)

    def forward(self, src, flow):
        new_locs = self.grid + flow
        shape = flow.shape[2:]

        for i in range(len(shape)):
            new_locs[:, i, ...] = 2 * (new_locs[:, i, ...] / (shape[i] - 1) - 0.5)

        new_locs = new_locs.permute(0, 2, 3, 4, 1)
        new_locs = new_locs[..., [2, 1, 0]]

        return nnf.grid_sample(src, new_locs, align_corners=True, mode=self.mode)


class SpatialTransformer2(nn.Module):

    def __init__(self):
        super().__init__()


    def forward(self, src, flow, mode='bilinear'):
        shape = flow.shape[2:]

        vectors = [torch.arange(0, s) for s in shape]
        grids = torch.meshgrid(vectors)
        grid = torch.stack(grids)
        grid = torch.unsqueeze(grid, 0)
        grid = grid.type(torch.cuda.FloatTensor)

        new_locs = grid + flow

        for i in range(len(shape)):
            new_locs[:, i, ...] = 2 * (new_locs[:, i, ...] / (shape[i] - 1) - 0.5)

        new_locs = new_locs.permute(0, 2, 3, 4, 1)
        new_locs = new_locs[..., [2, 1, 0]]

        return nnf.grid_sample(src, new_locs, align_corners=True, mode=mode)


def compute_module_memory_usage(model, input_size, device='cuda'):
    model = model.to(device)
    memory_usage = {}

    model.eval()


    def forward_hook(module, input, output):
        activation_memory = 0
        if isinstance(output, (tuple, list)):
            for out in output:
                pass
        else:
            activation_memory = output.numel() * output.element_size()

        memory_usage[module] = activation_memory / (1024 ** 2)

    hooks = []
    for module in model.modules():
        hooks.append(module.register_forward_hook(forward_hook))

    with torch.no_grad():
        if len(input_size) == 2:
            model(input_size[0], input_size[1])
        elif len(input_size) == 3:
            model(input_size[0], input_size[1], input_size[2])
        elif len(input_size) == 1:
            model(input_size[0])
        else:
            model(input_size[0], input_size[1], input_size[2], input_size[3], 0)
    for hook in hooks:
        hook.remove()

    for name, module in model.named_modules():
        param_memory = sum(p.numel() * p.element_size() for p in module.parameters())
        param_memory /= (1024 ** 2)

        if module in memory_usage:
            memory_usage[module] += param_memory
        else:
            memory_usage[module] = param_memory

    total_memory_usage = sum(memory_usage.values())

    module_memory_usage = {}
    for name, module in model.named_modules():
        if module in memory_usage:
            module_memory_usage[name] = memory_usage[module]

    return module_memory_usage, total_memory_usage
