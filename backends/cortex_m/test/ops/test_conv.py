# Copyright 2025-2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


import pytest
import torch
from executorch.backends.arm.test.common import parametrize, xfail_type
from executorch.backends.cortex_m.library import cmsis_nn
from executorch.backends.cortex_m.passes.scratch_buffer_sizes import (
    required_cmsis_nn_buffer_sizes,
)
from executorch.backends.cortex_m.quantizer import INT4_PER_CHANNEL_CONFIG
from executorch.backends.cortex_m.quantizer.quantizer import CortexMQuantizer
from executorch.backends.cortex_m.target_config import CortexM, CortexMTargetConfig
from executorch.backends.cortex_m.test.tester import (
    CortexMRunPasses,
    CortexMTester,
    McuTestCase,
    ramp_tensor,
)
from executorch.backends.cortex_m.utils import pack_int4, unpack_int4
from executorch.backends.test.harness.stages import Quantize, StageType
from executorch.backends.transforms.utils import get_param_tensor
from executorch.exir.dialects._ops import ops as exir_ops


class CortexMConv1D(torch.nn.Module):
    ops_before_transforms: dict[str, int] = {}
    ops_after_transforms: dict[str, int] = {}

    def __init__(self, *args, **kwargs):
        super().__init__()
        self.conv = torch.nn.Conv1d(*args, **kwargs, bias=False)

    def forward(self, x):
        return self.conv(x)


class CortexMConv2D(torch.nn.Module):
    ops_before_transforms = {
        "executorch_exir_dialects_edge__ops_aten_convolution_default": 1,
        "executorch_exir_dialects_edge__ops_quantized_decomposed_quantize_per_tensor_default": 2,
        "executorch_exir_dialects_edge__ops_quantized_decomposed_dequantize_per_tensor_default": 2,
        "executorch_exir_dialects_edge__ops_quantized_decomposed_dequantize_per_channel_default": 1,
    }

    ops_after_transforms = {
        "executorch_exir_dialects_edge__ops_cortex_m_quantized_conv2d_default": 1,
        "executorch_exir_dialects_edge__ops_cortex_m_quantize_per_tensor_default": 1,
        "executorch_exir_dialects_edge__ops_cortex_m_dequantize_per_tensor_default": 1,
    }

    def __init__(self, *args, **kwargs):
        super().__init__()
        self.conv = torch.nn.Conv2d(*args, **kwargs, bias=False)
        self.conv.weight.data.fill_(1.0)

    def forward(self, x):
        return self.conv(x)


class CortexMConv2DBias(torch.nn.Module):
    ops_before_transforms = {
        "executorch_exir_dialects_edge__ops_aten_convolution_default": 1,
        "executorch_exir_dialects_edge__ops_quantized_decomposed_quantize_per_tensor_default": 2,
        "executorch_exir_dialects_edge__ops_quantized_decomposed_dequantize_per_tensor_default": 2,
        "executorch_exir_dialects_edge__ops_quantized_decomposed_dequantize_per_channel_default": 2,
    }

    ops_after_transforms = {
        "executorch_exir_dialects_edge__ops_cortex_m_quantized_conv2d_default": 1,
        "executorch_exir_dialects_edge__ops_cortex_m_quantize_per_tensor_default": 1,
        "executorch_exir_dialects_edge__ops_cortex_m_dequantize_per_tensor_default": 1,
    }

    def __init__(self, *args, **kwargs):
        super().__init__()
        self.conv = torch.nn.Conv2d(*args, **kwargs, bias=True)

    def forward(self, x):

        return self.conv(x)


class CortexMConv3D(torch.nn.Module):
    ops_before_transforms: dict[str, int] = {}
    ops_after_transforms: dict[str, int] = {}

    def __init__(self, *args, **kwargs):
        super().__init__()
        self.conv = torch.nn.Conv3d(*args, **kwargs, bias=False)

    def forward(self, x):
        return self.conv(x)


class CortexMConv2Dx3(torch.nn.Module):
    ops_before_transforms = {
        "executorch_exir_dialects_edge__ops_aten_convolution_default": 3,
        "executorch_exir_dialects_edge__ops_quantized_decomposed_quantize_per_tensor_default": 4,
        "executorch_exir_dialects_edge__ops_quantized_decomposed_dequantize_per_tensor_default": 4,
        "executorch_exir_dialects_edge__ops_quantized_decomposed_dequantize_per_channel_default": 3,
    }

    ops_after_transforms = {
        "executorch_exir_dialects_edge__ops_cortex_m_quantized_conv2d_default": 3,
        "executorch_exir_dialects_edge__ops_cortex_m_quantize_per_tensor_default": 1,
        "executorch_exir_dialects_edge__ops_cortex_m_dequantize_per_tensor_default": 1,
    }

    def __init__(self):
        super().__init__()
        self.conv1 = torch.nn.Conv2d(3, 8, 3, padding=1, bias=False)
        self.conv2 = torch.nn.Conv2d(8, 16, 3, padding=1, bias=False)
        self.conv3 = torch.nn.Conv2d(16, 8, 3, padding=1, bias=False)

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        return x


class CortexMDepthwiseConv2D(torch.nn.Module):
    ops_before_transforms = {
        "executorch_exir_dialects_edge__ops_aten_convolution_default": 1,
        "executorch_exir_dialects_edge__ops_quantized_decomposed_quantize_per_tensor_default": 2,
        "executorch_exir_dialects_edge__ops_quantized_decomposed_dequantize_per_tensor_default": 2,
        "executorch_exir_dialects_edge__ops_quantized_decomposed_dequantize_per_channel_default": 1,
    }

    ops_after_transforms = {
        "executorch_exir_dialects_edge__ops_cortex_m_quantized_depthwise_conv2d_default": 1,
        "executorch_exir_dialects_edge__ops_cortex_m_quantize_per_tensor_default": 1,
        "executorch_exir_dialects_edge__ops_cortex_m_dequantize_per_tensor_default": 1,
    }

    def __init__(self, *args, **kwargs):
        super().__init__()
        self.conv = torch.nn.Conv2d(*args, **kwargs, bias=False)

    def forward(self, x):
        return self.conv(x)


class CortexMDepthwiseConv2DBias(torch.nn.Module):
    ops_before_transforms = {
        "executorch_exir_dialects_edge__ops_aten_convolution_default": 1,
        "executorch_exir_dialects_edge__ops_quantized_decomposed_quantize_per_tensor_default": 2,
        "executorch_exir_dialects_edge__ops_quantized_decomposed_dequantize_per_tensor_default": 2,
        "executorch_exir_dialects_edge__ops_quantized_decomposed_dequantize_per_channel_default": 2,
    }

    ops_after_transforms = {
        "executorch_exir_dialects_edge__ops_cortex_m_quantized_depthwise_conv2d_default": 1,
        "executorch_exir_dialects_edge__ops_cortex_m_quantize_per_tensor_default": 1,
        "executorch_exir_dialects_edge__ops_cortex_m_dequantize_per_tensor_default": 1,
    }

    def __init__(self, *args, **kwargs):
        super().__init__()
        self.conv = torch.nn.Conv2d(*args, **kwargs, bias=True)

    def forward(self, x):
        return self.conv(x)


# in_channels, out_channels, kernel_size, stride, padding, dilation, groups, bias, padding_mode
test_cases = {
    "conv2d": McuTestCase(
        model=CortexMConv2D(2, 4, 3),
        example_inputs=(
            ramp_tensor(1, 5, (1, 2, 5, 5)).to(memory_format=torch.channels_last),
        ),
    ),
    "conv2d_stride": McuTestCase(
        model=CortexMConv2D(3, 4, (1, 2), stride=2),
        example_inputs=(
            ramp_tensor(-100, 10, (3, 3, 8, 8)).to(memory_format=torch.channels_last),
        ),
    ),
    "conv2d_padding": McuTestCase(
        model=CortexMConv2D(3, 2, 3, padding=(4, 1)),
        example_inputs=(
            ramp_tensor(0, 1, (2, 3, 5, 5)).to(memory_format=torch.channels_last),
        ),
    ),
    "conv2d_dilation": McuTestCase(
        model=CortexMConv2D(1, 4, 3, dilation=(2, 2)),
        example_inputs=(
            ramp_tensor(0, 10, (3, 1, 8, 8)).to(memory_format=torch.channels_last),
        ),
    ),
    # A bias-less grouped convolution is what needs a bias synthesized for it, so
    # keep this case bias-less, keep groups > 1, and keep the reference output
    # away from saturation: the previous 1x1-output version summed an
    # all-positive ramp straight to qmax, where a wrong result is
    # indistinguishable from the correct one.
    "conv2d_groups": McuTestCase(
        model=CortexMConv2D(4, 4, 3, padding=1, groups=2),
        example_inputs=(
            ramp_tensor(-5, 5, (1, 4, 8, 8)).to(memory_format=torch.channels_last),
        ),
    ),
    "conv2d_groups_bias": McuTestCase(
        model=CortexMConv2DBias(4, 4, 3, padding=1, groups=2),
        example_inputs=(
            ramp_tensor(-5, 5, (1, 4, 8, 8)).to(memory_format=torch.channels_last),
        ),
    ),
    "conv2d_bias_ch_out_1": McuTestCase(
        model=CortexMConv2DBias(5, 1, 1),
        example_inputs=(
            ramp_tensor(0, 10, (2, 5, 3, 3)).to(memory_format=torch.channels_last),
        ),
    ),
    "conv2d_bias_ch_out_4": McuTestCase(
        model=CortexMConv2DBias(5, 4, (1, 2)),
        example_inputs=(
            ramp_tensor(-3, 3, (2, 5, 10, 10)).to(memory_format=torch.channels_last),
        ),
    ),
    "conv2d_nchw": McuTestCase(
        model=CortexMConv2D(5, 5, 1),
        example_inputs=(ramp_tensor(0, 10, (1, 5, 8, 8)),),
    ),
    "conv1d": McuTestCase(
        model=CortexMConv1D(1, 1, 1),
        example_inputs=(ramp_tensor(0, 10, (1, 3, 2)),),
    ),
    # Contiguous on purpose: the Arm test runner only reorders NHWC inputs and its
    # own 5-D order, so a channels_last_3d input would reach the simulator in the
    # wrong byte order.
    "conv3d": McuTestCase(
        model=CortexMConv3D(2, 4, (2, 3, 3), stride=(1, 2, 2), padding=1),
        example_inputs=(ramp_tensor(-10, 10, (2, 2, 4, 6, 6)),),
    ),
    "conv2d_x3": McuTestCase(
        model=CortexMConv2Dx3(),
        example_inputs=(
            ramp_tensor(0, 10, (1, 3, 8, 8)).to(memory_format=torch.channels_last),
        ),
    ),
    # Depthwise convolution tests (groups == in_channels)
    "depthwise_conv2d": McuTestCase(
        model=CortexMDepthwiseConv2D(4, 4, 3, groups=4),
        example_inputs=(
            ramp_tensor(1, 5, (1, 4, 8, 8)).to(memory_format=torch.channels_last),
        ),
    ),
    "depthwise_conv2d_multiplier": McuTestCase(
        model=CortexMDepthwiseConv2D(3, 6, 3, groups=3),
        example_inputs=(
            ramp_tensor(0, 10, (1, 3, 8, 8)).to(memory_format=torch.channels_last),
        ),
    ),
    "depthwise_conv2d_stride": McuTestCase(
        model=CortexMDepthwiseConv2D(4, 4, 3, stride=2, groups=4),
        example_inputs=(
            ramp_tensor(-50, 50, (1, 4, 8, 8)).to(memory_format=torch.channels_last),
        ),
    ),
    "depthwise_conv2d_padding": McuTestCase(
        model=CortexMDepthwiseConv2D(2, 2, 5, padding=2, groups=2),
        example_inputs=(
            ramp_tensor(0, 1, (1, 2, 5, 5)).to(memory_format=torch.channels_last),
        ),
    ),
    "depthwise_conv2d_bias": McuTestCase(
        model=CortexMDepthwiseConv2DBias(3, 3, 3, padding=1, groups=3),
        example_inputs=(
            ramp_tensor(-10, 10, (1, 3, 6, 6)).to(memory_format=torch.channels_last),
        ),
    ),
    "depthwise_conv2d_stride_padding_bias": McuTestCase(
        model=CortexMDepthwiseConv2DBias(4, 4, 3, stride=2, padding=1, groups=4),
        example_inputs=(
            ramp_tensor(0, 5, (1, 4, 8, 8)).to(memory_format=torch.channels_last),
        ),
    ),
    "depthwise_conv2d_1x1": McuTestCase(
        model=CortexMDepthwiseConv2D(4, 8, 1, groups=4),
        example_inputs=(
            ramp_tensor(0, 10, (1, 4, 8, 8)).to(memory_format=torch.channels_last),
        ),
    ),
    "depthwise_conv2d_multiplier_4": McuTestCase(
        model=CortexMDepthwiseConv2D(2, 8, 3, groups=2),
        example_inputs=(
            ramp_tensor(0, 10, (1, 2, 8, 8)).to(memory_format=torch.channels_last),
        ),
    ),
    "depthwise_conv2d_asymmetric_kernel": McuTestCase(
        model=CortexMDepthwiseConv2D(4, 4, (1, 3), groups=4),
        example_inputs=(
            ramp_tensor(0, 10, (1, 4, 8, 8)).to(memory_format=torch.channels_last),
        ),
    ),
    "depthwise_conv2d_asymmetric_stride": McuTestCase(
        model=CortexMDepthwiseConv2D(3, 3, 3, stride=(2, 1), padding=(1, 0), groups=3),
        example_inputs=(
            ramp_tensor(0, 10, (1, 3, 8, 8)).to(memory_format=torch.channels_last),
        ),
    ),
    "depthwise_conv2d_5x5": McuTestCase(
        model=CortexMDepthwiseConv2D(4, 4, 5, padding=2, groups=4),
        example_inputs=(
            ramp_tensor(0, 10, (1, 4, 8, 8)).to(memory_format=torch.channels_last),
        ),
    ),
    "depthwise_conv2d_minimal_spatial": McuTestCase(
        model=CortexMDepthwiseConv2D(
            2, 2, 3, padding=1, groups=2
        ),  # 3x3 kernel on 1x1 input
        example_inputs=(
            ramp_tensor(0, 10, (1, 2, 1, 1)).to(memory_format=torch.channels_last),
        ),
    ),
    # Single-channel depthwise convolution tests (in_channels == groups == 1)
    "depthwise_conv2d_single_channel": McuTestCase(
        model=CortexMDepthwiseConv2D(1, 1, 3, groups=1),
        example_inputs=(
            ramp_tensor(0, 10, (1, 1, 8, 8)).to(memory_format=torch.channels_last),
        ),
    ),
    "depthwise_conv2d_single_channel_multiplier": McuTestCase(
        model=CortexMDepthwiseConv2D(1, 3, 3, groups=1),
        example_inputs=(
            ramp_tensor(0, 10, (1, 1, 8, 8)).to(memory_format=torch.channels_last),
        ),
    ),
}


xfails_dialect: dict[str, xfail_type] = {
    "conv1d": "Currently not supported.",
    "conv2d_nchw": "Currently not supported.",
}


@parametrize("test_case", test_cases, xfails=xfails_dialect)
def test_dialect_conv2d(test_case, cortex_m_target):
    tester = CortexMTester(
        test_case.model, test_case.example_inputs, target_config=cortex_m_target
    )
    tester.test_dialect(
        test_case.model.ops_before_transforms,
        {
            (
                name.replace(
                    "quantized_conv2d_default", "quantized_conv2d_packed_default"
                )
                if cortex_m_target.backend == cmsis_nn.Backend.MVE
                and cmsis_nn.is_aot_enabled()
                else name
            ): count
            for name, count in test_case.model.ops_after_transforms.items()
        },
        qtol=1,
    )


xfails_implementation: dict[str, xfail_type] = {
    "conv1d": "Currently not supported.",
}


@parametrize("test_case", test_cases, xfails=xfails_implementation)
def test_implementation_conv2d(test_case, cortex_m_target):
    tester = CortexMTester(
        test_case.model, test_case.example_inputs, target_config=cortex_m_target
    )
    tester.test_implementation(qtol=2)


@parametrize(
    "test_case",
    {name: test_cases[name] for name in ("conv2d_groups", "depthwise_conv2d")},
)
def test_grouped_conv2d_bias_is_populated(test_case, cortex_m_target):
    """Assert a bias-less grouped convolution reaches the kernel with a bias.

    The numeric cases only cover this on the FVP leg and only while their
    reference output stays clear of saturation, and the depthwise kernel
    offsets the bias by whole channel blocks, so it takes hundreds of channels
    before a missing bias shows up at all -- far more than any case here.
    """
    tester = CortexMTester(
        test_case.model, test_case.example_inputs, target_config=cortex_m_target
    )
    tester.quantize()
    tester.export()
    tester.to_edge()
    tester.run_passes()

    module = tester.get_artifact(StageType.RUN_PASSES).exported_program().module()
    grouped_convs = (
        exir_ops.edge.cortex_m.quantized_conv2d.default,
        exir_ops.edge.cortex_m.quantized_conv2d_packed.default,
        exir_ops.edge.cortex_m.quantized_depthwise_conv2d.default,
    )
    [conv_node] = [
        n
        for n in module.graph.nodes
        if n.op == "call_function" and n.target in grouped_convs
    ]
    assert conv_node.args[2] is not None


@pytest.mark.parametrize(
    "backend", [cmsis_nn.Backend.SCALAR, cmsis_nn.Backend.DSP, cmsis_nn.Backend.MVE]
)
@pytest.mark.parametrize("out_channels", [1, 8, 9, 64])
def test_dialect_single_channel_dispatch(backend, out_channels):
    model = torch.nn.Conv2d(1, out_channels, 3, bias=False).eval()
    inputs = (torch.randn(1, 1, 8, 8).to(memory_format=torch.channels_last),)
    config = CortexMTargetConfig(cpu=CortexM.M55, isa=backend)
    tester = CortexMTester(model, inputs, target_config=config)
    tester.quantize().export().to_edge().run_passes()
    tester.run_method_and_compare_outputs(inputs=inputs, qtol=1)
    graph = tester.get_artifact(StageType.RUN_PASSES).exported_program().graph
    regular = backend == cmsis_nn.Backend.MVE and out_channels > 8
    expected = (
        exir_ops.edge.cortex_m.quantized_conv2d_packed.default
        if regular
        else exir_ops.edge.cortex_m.quantized_depthwise_conv2d.default
    )
    assert sum(node.target == expected for node in graph.nodes) == 1


@pytest.mark.parametrize("out_channels", [1, 8, 9, 64])
def test_implementation_single_channel_dispatch(out_channels, cortex_m_target):
    model = torch.nn.Conv2d(1, out_channels, 3, bias=False).eval()
    inputs = (torch.randn(1, 1, 8, 8).to(memory_format=torch.channels_last),)
    CortexMTester(model, inputs, target_config=cortex_m_target).test_implementation(
        qtol=1
    )


def _int4_conv_tester(model, inputs, target_config, use_explicit_layout=False):
    tester = CortexMTester(model, inputs, target_config=target_config)
    quantizer = CortexMQuantizer(
        use_explicit_layout=use_explicit_layout
    ).set_node_target(torch.ops.aten.conv2d.default, INT4_PER_CHANNEL_CONFIG)
    tester.quantize(Quantize(quantizer, calibration_samples=[inputs]))
    return (
        tester.export()
        .to_edge()
        .run_passes(
            CortexMRunPasses(
                target_config=target_config, use_explicit_layout=use_explicit_layout
            )
        )
    )


def _conv_nodes(tester):
    graph = tester.get_artifact(StageType.RUN_PASSES).exported_program().graph
    return [
        node
        for node in graph.nodes
        if node.op == "call_function" and "conv2d" in str(node.target)
    ]


def _channels_last_input(channels, height=9, width=8, batch=1):
    return (
        torch.randn(batch, channels, height, width).to(
            memory_format=torch.channels_last
        ),
    )


# in_channels, multiplier, kernel, and Conv2d keyword arguments. Odd channel
# counts make consecutive kernel positions start in different nibbles. 19
# channels exceed one MVE vector.
int4_depthwise_cases = {
    "even_channels": (4, 1, 3, {}),
    "odd_channels": (5, 1, 3, {"padding": 1}),
    "no_bias": (5, 1, 3, {"bias": False}),
    "wide": (19, 1, 3, {"padding": 1, "stride": 2}),
    "asymmetric_kernel": (3, 1, (1, 5), {"padding": (0, 2), "stride": (2, 1)}),
    "multiplier_even": (3, 2, 3, {"padding": 1}),
    "multiplier_odd": (3, 3, 3, {"padding": 1}),
    "single_channel": (1, 9, 3, {}),
}
# The Python reference op cannot run dilated depthwise convolutions, for int8
# weights either, so only the on-target test covers them.
int4_depthwise_implementation_cases = {
    **int4_depthwise_cases,
    "dilation": (5, 1, 3, {"dilation": 2}),
}


@pytest.mark.parametrize("use_explicit_layout", [False, True])
@parametrize("test_case", int4_depthwise_cases)
def test_dialect_int4_depthwise(test_case, use_explicit_layout, cortex_m_target):
    channels, multiplier, kernel, kwargs = test_case
    out_channels = channels * multiplier
    model = torch.nn.Conv2d(
        channels, out_channels, kernel, groups=channels, **kwargs
    ).eval()
    inputs = (
        (torch.randn(1, channels, 9, 8),)
        if use_explicit_layout
        else _channels_last_input(channels)
    )
    tester = _int4_conv_tester(model, inputs, cortex_m_target, use_explicit_layout)
    tester.run_method_and_compare_outputs(inputs=inputs, qtol=1)

    [conv] = _conv_nodes(tester)
    ops = exir_ops.edge.cortex_m
    assert conv.target == (
        ops.quantized_depthwise_conv2d_s4_nhwc.default
        if use_explicit_layout
        else ops.quantized_depthwise_conv2d_s4.default
    )
    filter_shape = list(conv.kwargs["filter_shape"])
    assert filter_shape == [1, *model.kernel_size, out_channels]
    program = tester.get_artifact(StageType.RUN_PASSES).exported_program()
    packed = get_param_tensor(program, conv.args[1])
    assert packed.numel() == (model.weight.numel() + 1) // 2
    weights = unpack_int4(packed, filter_shape)
    # Per-channel scaling uses the full range of every filter.
    assert weights.abs().amax(dim=(0, 1, 2)).eq(7).all()
    # The planned scratch matches what the kernel asks for.
    [scratch_size] = required_cmsis_nn_buffer_sizes(conv, cortex_m_target.backend)
    assert conv.args[13].meta["val"].numel() == scratch_size


@parametrize("test_case", int4_depthwise_implementation_cases)
def test_implementation_int4_depthwise(test_case, cortex_m_target):
    channels, multiplier, kernel, kwargs = test_case
    model = torch.nn.Conv2d(
        channels, channels * multiplier, kernel, groups=channels, **kwargs
    ).eval()
    inputs = _channels_last_input(channels)
    tester = _int4_conv_tester(model, inputs, cortex_m_target)
    tester.to_executorch().serialize()
    tester.run_method_and_compare_outputs(inputs=inputs, qtol=1)


def test_dialect_int4_config_packs_only_depthwise(cortex_m_target):
    """The pointwise convolution cannot be packed, so it keeps int8 weights."""
    model = torch.nn.Sequential(
        torch.nn.Conv2d(6, 6, 3, padding=1, groups=6),
        torch.nn.ReLU(),
        torch.nn.Conv2d(6, 8, 1),
    ).eval()
    inputs = _channels_last_input(6)
    tester = _int4_conv_tester(model, inputs, cortex_m_target)
    tester.run_method_and_compare_outputs(inputs=inputs, qtol=1)
    depthwise, pointwise = _conv_nodes(tester)
    ops = exir_ops.edge.cortex_m
    assert depthwise.target == ops.quantized_depthwise_conv2d_s4.default
    assert "s4" not in str(pointwise.target)
    program = tester.get_artifact(StageType.RUN_PASSES).exported_program()
    assert get_param_tensor(program, pointwise.args[1]).abs().max() > 8


def test_dialect_int4_config_batched_depthwise_keeps_int8(cortex_m_target):
    """Only batch size 1 lowers to depthwise."""
    model = torch.nn.Conv2d(4, 4, 3, groups=4).eval()
    inputs = _channels_last_input(4, batch=2)
    tester = _int4_conv_tester(model, inputs, cortex_m_target)
    tester.run_method_and_compare_outputs(inputs=inputs, qtol=1)
    [conv] = _conv_nodes(tester)
    assert "depthwise" not in str(conv.target)
    program = tester.get_artifact(StageType.RUN_PASSES).exported_program()
    assert get_param_tensor(program, conv.args[1]).abs().max() > 8


def test_int4_depthwise_rejects_wrong_filter_shape():
    weight = pack_int4(torch.ones(1, 2, 2, 3, dtype=torch.int8))
    with pytest.raises(ValueError, match="two int4 values per byte"):
        torch.ops.cortex_m.quantized_depthwise_conv2d_s4.default(
            torch.zeros(1, 3, 4, 4, dtype=torch.int8),
            weight,
            None,
            [1, 1],
            [0, 0],
            [1, 1],
            1,
            0,
            0,
            torch.full((3,), 1 << 30, dtype=torch.int32),
            torch.zeros(3, dtype=torch.int32),
            -128,
            127,
            torch.empty(0, dtype=torch.int8),
            filter_shape=[1, 3, 2, 3],
        )
