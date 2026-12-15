# SPDX-License-Identifier: MIT
"""pytest suite for barygrad Python bindings (CPU, optional D3D12, optional PyTorch)."""

from __future__ import annotations

import numpy as np
import pytest

import barygrad as bg


def _sample_triangle():
    positions = np.array(
        [
            [-0.6, -0.5, 0.2],
            [0.7, -0.4, 0.3],
            [0.1, 0.7, 0.25],
        ],
        dtype=np.float32,
    )
    indices = np.array([[0, 1, 2]], dtype=np.uint32)
    colors = np.array(
        [
            [1.0, 0.1, 0.2],
            [0.1, 1.0, 0.3],
            [0.2, 0.3, 1.0],
        ],
        dtype=np.float32,
    )
    mvp = bg.identity_mat4()
    return positions, indices, colors, mvp


def test_version_and_identity():
    assert bg.__version__ == f"{bg.VERSION_MAJOR}.{bg.VERSION_MINOR}.{bg.VERSION_PATCH}"
    mvp = bg.identity_mat4()
    assert mvp.shape == (4, 4)
    assert mvp.dtype == np.float32
    np.testing.assert_allclose(mvp, np.eye(4, dtype=np.float32))


def test_cpu_forward_and_extractors():
    pos, idx, colors, mvp = _sample_triangle()
    geom = bg.cpu.rasterize(pos, idx, mvp, (32, 32))
    assert geom.width == 32 and geom.height == 32

    tri_id = geom.tri_id()
    depth = geom.depth()
    uv = geom.uv()
    assert tri_id.shape == (32, 32) and tri_id.dtype == np.uint32
    assert depth.shape == (32, 32) and depth.dtype == np.float32
    assert uv.shape == (32, 32, 2) and uv.dtype == np.float32
    assert np.any(tri_id == 1)

    np.testing.assert_array_equal(tri_id, bg.cpu.pix2tri(pos, idx, mvp, (32, 32)))
    np.testing.assert_allclose(depth, bg.cpu.pix2depth(pos, idx, mvp, (32, 32)))

    img = bg.cpu.interpolate(pos, idx, mvp, geom, colors)
    assert img.shape == (32, 32, 3) and img.dtype == np.float32
    aa = bg.cpu.antialias(pos, idx, mvp, geom, img)
    assert aa.shape == (32, 32, 3) and aa.dtype == np.float32


def test_cpu_backward_and_adam_optimization():
    target_pos, idx, colors, mvp = _sample_triangle()
    init_pos = target_pos.copy()
    init_pos[0, 0] += 0.12
    init_pos[1, 1] -= 0.10

    res = (32, 32)
    t_geom = bg.cpu.rasterize(target_pos, idx, mvp, res)
    t_img = bg.cpu.interpolate(target_pos, idx, mvp, t_geom, colors)
    t_aa = bg.cpu.antialias(target_pos, idx, mvp, t_geom, t_img)

    pos = init_pos.copy()
    adam = bg.Adam(pos.size, bg.AdamOptions(lr=0.02))

    losses = []
    for _ in range(25):
        geom = bg.cpu.rasterize(pos, idx, mvp, res)
        img = bg.cpu.interpolate(pos, idx, mvp, geom, colors)
        aa = bg.cpu.antialias(pos, idx, mvp, geom, img)
        diff = aa - t_aa
        losses.append(float(np.mean(diff * diff)))
        dL_d_aa = (2.0 / diff.size) * diff.astype(np.float32)

        dL_d_img, g_pos_aa = bg.cpu.antialias_backward(pos, idx, mvp, geom, img, dL_d_aa)
        _, g_uv, g_w = bg.cpu.interpolate_backward(pos, idx, mvp, geom, colors, dL_d_img)
        g_pos_rast = bg.cpu.rasterize_backward(pos, idx, mvp, geom, dL_d_uv=g_uv, dL_d_clip_w=g_w)
        adam.step(pos, g_pos_aa + g_pos_rast)

    assert losses[-1] < losses[0] * 0.25
    assert adam.step_count == 25


def test_cpu_texture_forward_and_backward():
    pos, idx, _, mvp = _sample_triangle()
    uvs = np.array([[0.1, 0.1], [0.9, 0.1], [0.5, 0.9]], dtype=np.float32)
    geom = bg.cpu.rasterize(pos, idx, mvp, (24, 24))
    uv_img = bg.cpu.interpolate(pos, idx, mvp, geom, uvs)

    tex = np.linspace(0.0, 1.0, 8 * 8 * 3, dtype=np.float32).reshape(8, 8, 3)
    opts = bg.TextureOptions(bg.TextureFilterMode.BILINEAR, bg.TextureBoundaryMode.CLAMP, 0.0)
    sampled = bg.cpu.texture(tex, uv_img, geom, opts)
    assert sampled.shape == (24, 24, 3)

    dL_d_img = np.ones_like(sampled)
    g_tex, g_uv = bg.cpu.texture_backward(tex, uv_img, geom, dL_d_img, opts)
    assert g_tex.shape == tex.shape
    assert g_uv.shape == uv_img.shape
    assert np.any(g_tex != 0.0)
    assert np.any(g_uv != 0.0)


@pytest.mark.skipif(not bg.HAS_D3D12, reason="D3D12 backend not built")
def test_d3d12_parity_and_optimizer():
    pos, idx, colors, mvp = _sample_triangle()
    ctx = bg.d3d12.Context()
    assert ctx.valid()

    res = (32, 32)
    geom_cpu = bg.cpu.rasterize(pos, idx, mvp, res)
    geom_gpu = bg.d3d12.rasterize(ctx, pos, idx, mvp, res)
    img_cpu = bg.cpu.interpolate(pos, idx, mvp, geom_cpu, colors)
    img_gpu = bg.d3d12.interpolate(ctx, pos, idx, mvp, geom_cpu, colors)
    np.testing.assert_allclose(img_cpu, img_gpu, atol=1e-4)

    aa_cpu = bg.cpu.antialias(pos, idx, mvp, geom_cpu, img_cpu)
    aa_gpu = bg.d3d12.antialias(ctx, pos, idx, mvp, geom_cpu, img_cpu)
    np.testing.assert_allclose(aa_cpu, aa_gpu, atol=1e-3)

    init_pos = pos.copy()
    init_pos[0, 0] += 0.12
    opt = bg.d3d12.Optimizer(ctx, res, attr_channels=3)
    opt.set_scene(init_pos, idx, colors, mvp)
    opt.set_target_image(aa_cpu)
    loss1 = opt.run(1, 0.02)
    loss30 = opt.run(30, 0.02)
    assert loss30 < loss1

    timings = opt.profile(5, 0.02)
    assert len(timings) >= 6
    out_pos = opt.read_positions()
    assert out_pos.shape == pos.shape


def test_torch_autograd_bridge():
    torch = pytest.importorskip("torch")
    import barygrad.torch as bgt

    target_pos_np, idx_np, colors_np, mvp_np = _sample_triangle()
    res = (24, 24)
    t_geom = bg.cpu.rasterize(target_pos_np, idx_np, mvp_np, res)
    t_img = bg.cpu.interpolate(target_pos_np, idx_np, mvp_np, t_geom, colors_np)
    t_aa = torch.from_numpy(bg.cpu.antialias(target_pos_np, idx_np, mvp_np, t_geom, t_img))

    pos = torch.tensor(target_pos_np + np.array([[0.1, -0.05, 0.0], [0.0, 0.08, 0.0], [-0.05, 0.0, 0.0]], dtype=np.float32), requires_grad=True)
    colors = torch.tensor(colors_np, requires_grad=True)
    optim = torch.optim.Adam([pos], lr=0.02)

    losses = []
    for _ in range(20):
        optim.zero_grad()
        geom, depth = bgt.rasterize(pos, idx_np, mvp_np, res)
        img = bgt.interpolate(pos, idx_np, mvp_np, geom, colors)
        aa = bgt.antialias(pos, idx_np, mvp_np, geom, img)
        loss = torch.mean((aa - t_aa) ** 2) + 0.0 * torch.mean(depth)
        loss.backward()
        losses.append(float(loss.item()))
        optim.step()

    assert pos.grad is not None and torch.any(pos.grad != 0)
    assert colors.grad is not None and torch.any(colors.grad != 0)
    assert losses[-1] < losses[0] * 0.3


@pytest.mark.skipif(not bg.HAS_D3D12, reason="D3D12 backend unavailable")
def test_d3d12_adapters_and_batch_gpu_loop():
    adapters = bg.d3d12.enumerate_adapters()
    assert len(adapters) >= 1
    assert [a.luid for a in adapters] == [a.luid for a in bg.d3d12_enumerate_adapters()]
    sm66 = [a for a in adapters if a.supports_shader_model_6_6]
    assert len(sm66) >= 1

    opts = bg.d3d12.ContextOptions()
    opts.preference = bg.d3d12.AdapterPreference.ByLuid
    opts.adapter_luid = sm66[0].luid
    ctx = bg.d3d12.Context(opts)
    assert ctx.valid()
    assert ctx.adapter_info.luid == sm66[0].luid

    pos, idx, colors, mvp = _sample_triangle()
    res = (32, 32)
    t_geom = bg.cpu.rasterize(pos, idx, mvp, res)
    t_img = bg.cpu.interpolate(pos, idx, mvp, t_geom, colors)
    t_aa = bg.cpu.antialias(pos, idx, mvp, t_geom, t_img)

    init_pos = pos.copy()
    init_pos[0, 0] += 0.12

    d_pos = bg.d3d12.DeviceBuffer.from_numpy(ctx, init_pos)
    d_idx = bg.d3d12.DeviceBuffer.from_numpy(ctx, idx)
    d_attr = bg.d3d12.DeviceBuffer.from_numpy(ctx, colors)
    d_tgt = bg.d3d12.DeviceBuffer.from_numpy(ctx, t_aa)

    n_pix = res[0] * res[1]
    d_geom = bg.d3d12.DeviceBuffer.create(ctx, n_pix * 16)
    d_img = bg.d3d12.DeviceBuffer.create(ctx, n_pix * 3 * 4)
    d_aa = bg.d3d12.DeviceBuffer.create(ctx, n_pix * 3 * 4)
    d_gaa = bg.d3d12.DeviceBuffer.create(ctx, n_pix * 3 * 4)
    d_gimg = bg.d3d12.DeviceBuffer.create(ctx, n_pix * 3 * 4)
    d_guv = bg.d3d12.DeviceBuffer.create(ctx, n_pix * 2 * 4)
    d_gpos = bg.d3d12.DeviceBuffer.create(ctx, init_pos.nbytes)
    d_m = bg.d3d12.DeviceBuffer.create(ctx, init_pos.nbytes)
    d_v = bg.d3d12.DeviceBuffer.create(ctx, init_pos.nbytes)
    d_loss = bg.d3d12.DeviceBuffer.create(ctx, 4)

    gmesh = bg.d3d12.GpuMeshView(d_pos, d_idx, pos.shape[0], idx.shape[0])
    rbwd_in = bg.d3d12.GpuRasterizeBackwardInput(dL_d_uv=d_guv)
    adam_opts = bg.AdamOptions()
    adam_opts.lr = 0.02

    with ctx.batch():
        assert ctx.is_recording_batch
        for step in range(1, 11):
            bg.d3d12.rasterize_gpu(ctx, gmesh, mvp, res, d_geom)
            bg.d3d12.interpolate_gpu(ctx, gmesh, mvp, res, d_geom, d_attr, 3, d_img)
            bg.d3d12.antialias_gpu(ctx, gmesh, mvp, res, d_geom, d_img, 3, d_aa)
            bg.d3d12.loss_mse_gpu(
                ctx, res, 3, d_aa, d_tgt, d_gaa,
                out_loss_scalar=d_loss if step == 10 else None,
            )
            bg.d3d12.antialias_backward_gpu(
                ctx, gmesh, mvp, res, d_geom, d_img, 3, d_gaa, d_gimg, d_gpos
            )
            bg.d3d12.interpolate_backward_gpu(
                ctx, gmesh, mvp, res, d_geom, d_attr, 3, d_gimg, None, d_guv
            )
            bg.d3d12.rasterize_backward_gpu(ctx, gmesh, mvp, res, d_geom, rbwd_in, d_gpos)
            bg.d3d12.adam_step_gpu(ctx, d_pos, d_gpos, d_m, d_v, pos.size, step, adam_opts)

    assert not ctx.is_recording_batch
    final_loss = float(d_loss.download_f32(ctx)[0])
    out_pos = d_pos.download_f32(ctx).reshape(pos.shape)
    assert np.isfinite(final_loss) and final_loss >= 0.0
    assert not np.allclose(out_pos, init_pos)


def test_wave2_conventions_multicam_and_silhouette():
    pos, idx, colors, mvp = _sample_triangle()
    opts = bg.RasterizeOptions(
        y_direction=bg.YDirection.DOWN,
        depth_compare=bg.DepthCompare.GREATER,
        depth_mapping=bg.DepthMapping.ZERO_TO_ONE,
        clip_depth_range=False,
        z_buffer_init=-1.0,
        background_depth=0.0,
        sample_offset_x=0.5,
        sample_offset_y=0.5,
        fill_rule=bg.FillRule.TOP_LEFT,
        clip_w_mode=bg.ClipWMode.POSITIVE,
        geometry_mode=bg.GeometryMode.RAY_PLANE,
        edge_epsilon=0.0,
    )
    geom = bg.cpu.rasterize(pos, idx, mvp, (20, 20), opts)
    sil = geom.silhouette()
    assert sil.shape == (20, 20)
    assert set(np.unique(sil).tolist()).issubset({0.0, 1.0})

    mvps = np.stack([mvp, mvp], axis=0)
    vps = [bg.Viewport(0, 0, 16, 16), bg.Viewport(16, 0, 16, 16)]
    mc_geom = bg.cpu.rasterize(pos, idx, mvps, (32, 16), viewports=vps)
    mc_img = bg.cpu.interpolate(pos, idx, mvps, mc_geom, colors)
    mc_aa = bg.cpu.antialias(pos, idx, mvps, mc_geom, mc_img, mode=bg.AntialiasMode.EDGE_GRAD_PASSTHROUGH)
    np.testing.assert_allclose(mc_aa, mc_img)
    _, _, mc_w = bg.cpu.interpolate_backward(pos, idx, mvps, mc_geom, colors, np.ones_like(mc_img))
    assert mc_w.shape == (2, 3)

    if bg.HAS_D3D12:
        ctx = bg.d3d12.Context()
        d3d_geom = bg.d3d12.rasterize(ctx, pos, idx, mvps, (32, 16), viewports=vps)
        d3d_img = bg.d3d12.interpolate(ctx, pos, idx, mvps, d3d_geom, colors)
        np.testing.assert_allclose(d3d_img, mc_img, atol=1e-4)

    torch = pytest.importorskip("torch")
    import barygrad.torch as bgt

    tgt_pos, idx_np, _, _ = _sample_triangle()
    init_pos = tgt_pos + np.array([[0.15, -0.1, 0.0], [0.0, 0.12, 0.0], [-0.08, 0.0, 0.0]], dtype=np.float32)
    tgt_g = bg.cpu.rasterize(tgt_pos, idx_np, mvp, (24, 24))
    tgt_sil = torch.from_numpy(tgt_g.silhouette())

    def run_sil_check(d3d_ctx=None):
        p = torch.tensor(init_pos, requires_grad=True)
        g, _ = bgt.rasterize(p, idx_np, mvps, (32, 16), viewports=vps, ctx=d3d_ctx)
        img = bgt.interpolate(p, idx_np, mvps, g, torch.tensor(colors), viewports=vps, ctx=d3d_ctx)
        assert img.shape == (16, 32, 3)
        img.sum().backward()
        assert p.grad is not None and torch.any(p.grad != 0)

        p2 = torch.tensor(init_pos, requires_grad=True)
        g2, _ = bgt.rasterize(p2, idx_np, mvp, (24, 24), ctx=d3d_ctx)
        sil_t = bgt.silhouette(p2, idx_np, mvp, g2, mode=bg.AntialiasMode.EDGE_GRAD_PASSTHROUGH, ctx=d3d_ctx)
        assert set(torch.unique(sil_t.detach()).tolist()).issubset({0.0, 1.0})
        loss = torch.mean((sil_t - tgt_sil) ** 2)
        loss.backward()
        assert p2.grad is not None and torch.any(p2.grad != 0)

    run_sil_check(None)
    if bg.HAS_D3D12:
        run_sil_check(bg.d3d12.Context())

