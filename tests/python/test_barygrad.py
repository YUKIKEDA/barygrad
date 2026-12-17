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
    sm66 = [a for a in adapters if a.supports_barygrad]
    assert len(sm66) >= 1
    for a in sm66:
        assert a.supports_shader_model_6_6 and a.supports_wave_ops and a.supports_int64_shader_ops
        assert isinstance(a.supports_atomic_int64_group_shared, bool)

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


def test_conventions_multicam_and_silhouette():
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


def test_losses_regularizers_and_uniform_adam():
    # 1. CPU L1 zero-error subgradient and denominators
    pos, idx, colors, mvp = _sample_triangle()
    geom = bg.cpu.rasterize(pos, idx, mvp, (4, 4))
    pred = np.zeros((4, 4, 2), dtype=np.float32)
    target = np.zeros((4, 4, 2), dtype=np.float32)
    pred[0, 0, :] = [1.0, 2.0]
    target[0, 0, :] = [0.5, 2.0]  # diff = [+0.5, 0.0]

    l_all, g_all = bg.cpu.loss(
        pred, target, kind=bg.LossKind.L1, denominator=bg.LossDenominator.ALL_PIXELS, weight=2.0
    )
    assert np.isclose(l_all, 2.0 * 0.5 / 16.0)
    assert np.isclose(g_all[0, 0, 0], 2.0 / 16.0)
    assert g_all[0, 0, 1] == 0.0 and not np.signbit(g_all[0, 0, 1])

    l_elem, _ = bg.cpu.loss(pred, target, kind=bg.LossKind.L1, denominator=bg.LossDenominator.ALL_ELEMENTS)
    assert np.isclose(l_elem, 0.5 / 32.0)

    l_fg, _ = bg.cpu.loss(
        pred,
        target,
        kind=bg.LossKind.L1,
        denominator=bg.LossDenominator.FOREGROUND_PIXELS,
        geom=geom,
        foreground_only=True,
    )
    assert np.isfinite(l_fg)

    l_sum, _ = bg.cpu.loss(pred, target, kind=bg.LossKind.L1, denominator=bg.LossDenominator.SUM, weight=3.0)
    assert np.isclose(l_sum, 1.5)

    comp_opts = bg.CompositeLossOptions(
        image=bg.LossTermConfig(True, bg.LossKind.L1, bg.LossDenominator.ALL_ELEMENTS, 1.0, False),
        depth=bg.LossTermConfig(True, bg.LossKind.L2, bg.LossDenominator.FOREGROUND_PIXELS, 0.5, True),
        silhouette=bg.LossTermConfig(True, bg.LossKind.L1, bg.LossDenominator.ALL_PIXELS, 0.25, False),
    )
    tgt_dep = np.zeros((4, 4), dtype=np.float32)
    tgt_sil = geom.silhouette()
    c_val, c_gimg, c_gdep, c_gsil = bg.cpu.composite_loss(
        (4, 4),
        image_channels=2,
        pred_image=pred,
        target_image=target,
        geom=geom,
        target_depth=tgt_dep,
        target_silhouette=tgt_sil,
        opts=comp_opts,
    )
    assert np.isfinite(c_val)
    assert c_gimg.shape == pred.shape
    assert c_gdep.shape == (4, 4)
    assert c_gsil.shape == (4, 4)

    # 2. CPU graph Laplacian and normal regularizers
    quad_pos = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0],  # collinear for tri 2 -> degenerate initial normal
            [2.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    quad_idx = np.array([[0, 1, 2], [0, 2, 3], [0, 4, 5]], dtype=np.uint32)
    area = bg.cpu.mesh_surface_area(quad_pos, quad_idx)
    assert np.isclose(area, 1.0, atol=1e-5)

    csr = bg.cpu.build_graph_laplacian(quad_pos.shape[0], quad_idx)
    assert len(csr.vtx2idx_offset) == quad_pos.shape[0] + 1 and len(csr.idx2vtx) > 0
    l_ones = bg.cpu.multiply_graph_laplacian(csr, np.ones_like(quad_pos))
    np.testing.assert_allclose(l_ones, 0.0, atol=1e-6)

    lap_reg = bg.cpu.LaplacianRegularizer.create(quad_pos, quad_idx)
    assert lap_reg.initial_laplacian.shape == quad_pos.shape
    l0, g0 = lap_reg.forward_backward(quad_pos, bg.LaplacianRegularizerOptions(1.5, True))
    assert l0 == 0.0
    np.testing.assert_allclose(g0, 0.0, atol=1e-7)

    def_pos = quad_pos.copy()
    def_pos[2, 2] = 0.4
    def_pos[3, 1] = 1.25
    l1, g1 = lap_reg.forward_backward(def_pos, bg.LaplacianRegularizerOptions(1.5, False))
    assert l1 > 0.0 and np.any(g1 != 0.0)

    nrm = bg.cpu.tri_normals(def_pos, quad_idx)
    assert nrm.shape == (3, 3)
    gnrm = bg.cpu.tri_normals_backward(def_pos, quad_idx, np.ones_like(nrm))
    assert gnrm.shape == def_pos.shape

    nrm_reg = bg.cpu.NormalRegularizer.create(quad_pos, quad_idx, init_eps=1e-12)
    mask = nrm_reg.valid_mask
    assert nrm_reg.initial_unit_normals.shape == (3, 3)
    assert mask[0] == 1.0 and mask[1] == 1.0 and mask[2] == 0.0
    nl0, ng0 = nrm_reg.forward_backward(quad_pos, bg.NormalRegularizerOptions(1.0, 1e-6))
    assert nl0 == 0.0
    np.testing.assert_allclose(ng0, 0.0, atol=1e-7)
    nl1, ng1 = nrm_reg.forward_backward(def_pos, bg.NormalRegularizerOptions(1.0, 1e-6))
    assert nl1 > 0.0 and np.all(np.isfinite(ng1))

    # 3. UniformAdam (CPU)
    u_opts = bg.UniformAdamOptions(lr=0.05, vector_dim=3, non_finite_policy=bg.NonFiniteGradPolicy.SKIP_ITERATION)
    uadam = bg.UniformAdam(6, u_opts)
    params = np.array([1.0, 2.0, 3.0, -1.0, 0.5, 2.5], dtype=np.float32)
    grad = np.array([0.3, 0.6, 0.9, -0.1, 0.0, 0.2], dtype=np.float32)
    uadam.step(params, grad)
    assert uadam.step_count == 1 and uadam.skipped_steps == 0
    assert uadam.g1.shape == (6,) and uadam.g2.shape == (2,)
    bad_grad = grad.copy()
    bad_grad[4] = np.nan
    saved = params.copy()
    uadam.step(params, bad_grad)
    assert uadam.step_count == 1 and uadam.skipped_steps == 1
    np.testing.assert_array_equal(params, saved)
    uadam.set_lr(0.01)
    uadam.set_non_finite_policy(bg.NonFiniteGradPolicy.SKIP_ELEMENT)
    inf_grad = grad.copy()
    inf_grad[5] = np.inf
    uadam.step(params, inf_grad)
    assert uadam.step_count == 2
    assert params[0] != saved[0] and params[3] == saved[3]

    # 4. D3D12 parity & Optimizer
    if bg.HAS_D3D12:
        ctx = bg.d3d12.Context()
        d_l, d_g = bg.d3d12.loss(
            ctx, pred, target, kind=bg.LossKind.L1, denominator=bg.LossDenominator.ALL_PIXELS, weight=2.0
        )
        assert np.isclose(d_l, l_all, atol=1e-5)
        np.testing.assert_allclose(d_g, g_all, atol=1e-5)

        dc_val, dc_gimg, dc_gdep, dc_gsil = bg.d3d12.composite_loss(
            ctx, (4, 4), image_channels=2, pred_image=pred, target_image=target, geom=geom,
            target_depth=tgt_dep, target_silhouette=tgt_sil, opts=comp_opts,
        )
        assert np.isclose(dc_val, c_val, atol=1e-5)
        np.testing.assert_allclose(dc_gimg, c_gimg, atol=1e-5)
        np.testing.assert_allclose(dc_gdep, c_gdep, atol=1e-5)
        np.testing.assert_allclose(dc_gsil, c_gsil, atol=1e-5)

        g_lap = bg.d3d12.GpuLaplacianRegularizer.create(ctx, quad_pos, quad_idx)
        gl1, gg1 = g_lap.forward_backward(ctx, def_pos, bg.LaplacianRegularizerOptions(1.5, False))
        assert np.isclose(gl1, l1, atol=1e-5)
        np.testing.assert_allclose(gg1, g1, atol=1e-5)

        d_nrm = bg.d3d12.tri_normals(ctx, def_pos, quad_idx)
        np.testing.assert_allclose(d_nrm, nrm, atol=1e-5)
        d_gnrm = bg.d3d12.tri_normals_backward(ctx, def_pos, quad_idx, np.ones_like(nrm))
        np.testing.assert_allclose(d_gnrm, gnrm, atol=1e-5)

        g_nreg = bg.d3d12.GpuNormalRegularizer.create(ctx, quad_pos, quad_idx, init_eps=1e-12)
        gnl1, gng1 = g_nreg.forward_backward(ctx, def_pos, bg.NormalRegularizerOptions(1.0, 1e-6))
        assert np.isclose(gnl1, nl1, atol=1e-5)
        np.testing.assert_allclose(gng1, ng1, atol=1e-5)

        # GPU-resident UniformAdam batch step
        d_p = bg.d3d12.DeviceBuffer.from_numpy(ctx, np.array([1.0, 2.0, 3.0, -1.0, 0.5, 2.5], dtype=np.float32))
        d_gr = bg.d3d12.DeviceBuffer.from_numpy(ctx, grad)
        d_g1 = bg.d3d12.DeviceBuffer.create(ctx, 6 * 4)
        d_g2 = bg.d3d12.DeviceBuffer.create(ctx, 2 * 4)
        d_st = bg.d3d12.create_uniform_adam_state_gpu(ctx)
        with ctx.batch():
            bg.d3d12.uniform_adam_step_gpu(ctx, d_p, d_gr, d_g1, d_g2, d_st, 6, u_opts)
        st = bg.d3d12.read_uniform_adam_state(ctx, d_st)
        assert st.step_count == 1 and st.skipped_steps == 0

        # Optimizer with UniformAdam + silhouette + Laplacian + Normal
        tgt_pos, idx_tri, ones, mvp_tri = _sample_triangle()
        init_pos = tgt_pos + np.array([[0.12, -0.08, 0.0], [0.0, 0.1, 0.0], [-0.06, 0.0, 0.0]], dtype=np.float32)
        tgt_g = bg.cpu.rasterize(tgt_pos, idx_tri, mvp_tri, (24, 24))
        opt = bg.d3d12.Optimizer(ctx, (24, 24), 1)
        opt.set_optimizer_kind(bg.OptimizerKind.UNIFORM_ADAM)
        opt.set_uniform_adam_options(bg.UniformAdamOptions(lr=0.03))
        opt.set_antialias_mode(bg.AntialiasMode.EDGE_GRAD_PASSTHROUGH)
        sil_only = bg.CompositeLossOptions()
        sil_only.image.enabled = False
        opt.set_loss_options(sil_only)
        opt.set_scene(init_pos, idx_tri, np.ones((3, 1), dtype=np.float32), mvp_tri)
        opt.set_target_silhouette(tgt_g.silhouette(), 1.0, bg.LossKind.L1)
        opt.set_laplacian_options(bg.LaplacianRegularizerOptions(0.05, False))
        opt.set_normal_options(bg.NormalRegularizerOptions(0.05, 1e-6))
        loss0 = opt.run(1)
        opt.set_learning_rate(0.02)
        loss1 = opt.run(15)
        assert loss1 < loss0
        assert opt.read_step_count() == 16 and opt.read_skipped_steps() == 0


def test_torch_regularizers():
    torch = pytest.importorskip("torch")
    import barygrad.torch as bgt

    pos_np = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.3], [0.0, 1.0, 0.0]],
        dtype=np.float32,
    )
    def_np = pos_np + np.array([[0.1, 0.0, 0.2], [0.0, -0.1, 0.0], [0.0, 0.2, 0.4], [-0.1, 0.0, 0.1]], dtype=np.float32)
    idx_np = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.uint32)

    p_lap = torch.tensor(def_np, requires_grad=True)
    lv = bgt.graph_laplacian(p_lap, idx_np)
    (lv ** 2).sum().backward()
    assert p_lap.grad is not None and torch.any(p_lap.grad != 0)

    cpu_lap = bg.cpu.LaplacianRegularizer.create(pos_np, idx_np)
    cpu_nrm = bg.cpu.NormalRegularizer.create(pos_np, idx_np)

    def run_reg(lap_reg, nrm_reg, d3d_ctx=None):
        p1 = torch.tensor(def_np, requires_grad=True)
        loss_l = bgt.laplacian_loss(p1, lap_reg, bg.LaplacianRegularizerOptions(1.0, True), ctx=d3d_ctx)
        loss_l.backward()
        assert loss_l.item() > 0.0 and p1.grad is not None and torch.any(p1.grad != 0)

        p2 = torch.tensor(def_np, requires_grad=True)
        nrms = bgt.tri_normals(p2, idx_np, ctx=d3d_ctx)
        (nrms ** 2).sum().backward()
        assert p2.grad is not None and torch.any(p2.grad != 0)

        p3 = torch.tensor(def_np, requires_grad=True)
        loss_n = bgt.normal_loss(p3, nrm_reg, bg.NormalRegularizerOptions(1.0, 1e-6), ctx=d3d_ctx)
        loss_n.backward()
        assert loss_n.item() > 0.0 and p3.grad is not None and torch.any(p3.grad != 0)

    run_reg(cpu_lap, cpu_nrm, None)
    if bg.HAS_D3D12:
        ctx = bg.d3d12.Context()
        run_reg(
            bg.d3d12.GpuLaplacianRegularizer.create(ctx, pos_np, idx_np),
            bg.d3d12.GpuNormalRegularizer.create(ctx, pos_np, idx_np),
            ctx,
        )


def test_elastic_filter():
    pos = np.array(
        [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.0, 1.0, 0.0], [0.0, 1.0, 0.0], [3.0, 3.0, 0.0]],
        dtype=np.float32,
    )
    idx = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.uint32)
    areas = bg.cpu.vertex_areas(pos, idx)
    assert areas.shape == (5,)
    assert np.isclose(float(areas.sum()), bg.cpu.mesh_surface_area(pos, idx), atol=1e-5)
    assert areas[4] == 0.0

    rad = bg.cpu.adaptive_vertex_radii(pos, idx, scale=2.0, min_radius=1e-4)
    assert rad[4] == np.float32(1e-4)

    rhs = np.array(
        [[0.5, -0.2, 0.1], [0.0, 0.3, -0.4], [-0.1, 0.2, 0.3], [0.2, 0.1, -0.2], [1.0, 2.0, 3.0]],
        dtype=np.float32,
    )
    single_out = bg.cpu.elastic_filter(pos[:1], rhs[:1], opts=bg.ElasticFilterOptions(enabled=True, nu=0.2))
    np.testing.assert_allclose(single_out, rhs[:1], atol=1e-6)

    opts = bg.ElasticFilterOptions(
        enabled=True, nu=0.2, radius_mode=bg.ElasticRadiusMode.PER_VERTEX, adaptive_scale=2.0, min_radius=1e-4
    )
    qry = np.array([[0.5, 0.5, 0.2], [1.5, 0.2, -0.1]], dtype=np.float32)
    cpu_out = bg.cpu.elastic_filter(pos, rhs, query_positions=qry, opts=opts, source_radii=rad)
    assert cpu_out.shape == (2, 3) and np.all(np.isfinite(cpu_out))

    if bg.HAS_D3D12:
        ctx = bg.d3d12.Context()
        d_areas = bg.d3d12.vertex_areas(ctx, pos, idx)
        np.testing.assert_allclose(d_areas, areas, atol=1e-5)
        d_rad = bg.d3d12.adaptive_vertex_radii(ctx, pos, idx, scale=2.0, min_radius=1e-4)
        np.testing.assert_allclose(d_rad, rad, atol=1e-5)
        d_out = bg.d3d12.elastic_filter(ctx, pos, rhs, query_positions=qry, opts=opts, source_radii=rad)
        np.testing.assert_allclose(d_out, cpu_out, atol=1e-5)

        d_src = bg.d3d12.DeviceBuffer.from_numpy(ctx, pos)
        d_qry = bg.d3d12.DeviceBuffer.from_numpy(ctx, qry)
        d_rhs = bg.d3d12.DeviceBuffer.from_numpy(ctx, rhs)
        d_rad_buf = bg.d3d12.DeviceBuffer.from_numpy(ctx, rad)
        d_lhs = bg.d3d12.DeviceBuffer.create(ctx, 2 * 3 * 4)
        with ctx.batch():
            bg.d3d12.elastic_filter_gpu(ctx, 5, d_src, d_rhs, d_lhs, 2, d_qry, opts, d_rad_buf)
        np.testing.assert_allclose(d_lhs.download_f32(ctx).reshape(2, 3), cpu_out, atol=1e-5)

        tgt_pos, idx_tri, _, mvp_tri = _sample_triangle()
        init_pos = tgt_pos + np.array([[0.12, -0.08, 0.0], [0.0, 0.1, 0.0], [-0.06, 0.0, 0.0]], dtype=np.float32)
        tgt_g = bg.cpu.rasterize(tgt_pos, idx_tri, mvp_tri, (24, 24))
        opt = bg.d3d12.Optimizer(ctx, (24, 24), 1)
        opt.set_optimizer_kind(bg.OptimizerKind.UNIFORM_ADAM)
        opt.set_uniform_adam_options(bg.UniformAdamOptions(lr=0.03))
        opt.set_antialias_mode(bg.AntialiasMode.EDGE_GRAD_PASSTHROUGH)
        sil_only = bg.CompositeLossOptions()
        sil_only.image.enabled = False
        opt.set_loss_options(sil_only)
        opt.set_scene(init_pos, idx_tri, np.ones((3, 1), dtype=np.float32), mvp_tri)
        opt.set_target_silhouette(tgt_g.silhouette(), 1.0, bg.LossKind.L1)
        opt.set_elastic_filter_options(opts)
        opt.set_elastic_filter_radii(None)
        l0 = opt.run(1)
        l1 = opt.run(15)
        assert l1 < l0
        assert any(p.name == "ElasticFilter" for p in opt.profile(2))


def test_torch_elastic_filter():
    torch = pytest.importorskip("torch")
    import barygrad.torch as bgt

    pos_np = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.2], [0.0, 1.0, 0.0]],
        dtype=np.float32,
    )
    idx_np = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.uint32)
    opts = bg.ElasticFilterOptions(enabled=True, nu=0.2, radius_mode=bg.ElasticRadiusMode.PER_VERTEX, adaptive_scale=2.0)

    def run_elastic(d3d_ctx=None):
        p = torch.tensor(pos_np, requires_grad=True)
        rad = bgt.adaptive_vertex_radii(p, idx_np, 2.0, ctx=d3d_ctx)
        assert rad.shape == (4,)
        p_filt = bgt.elastic_grad_filter(p, opts=opts, indices=idx_np, ctx=d3d_ctx)
        ((p_filt[0] - 0.5) ** 2).sum().backward()
        assert p.grad is not None and torch.all(p.grad != 0)

    run_elastic(None)
    if bg.HAS_D3D12:
        run_elastic(bg.d3d12.Context())


def test_elastic_filter_accelerated():
    side = 30
    gx, gy = np.meshgrid(np.linspace(-1.0, 1.0, side), np.linspace(-1.0, 1.0, side))
    pos = np.stack([gx, gy, 0.25 * np.sin(gx * 4.0) * np.cos(gy * 3.0)], axis=-1).reshape(-1, 3).astype(np.float32)
    rhs = np.stack([np.sin(gx * 3.0), np.cos(gy * 2.5), 0.3 * gx], axis=-1).reshape(-1, 3).astype(np.float32)

    bf_opts = bg.ElasticFilterOptions(enabled=True, nu=0.2, fixed_radius=0.06, method=bg.ElasticFilterMethod.BRUTE_FORCE)
    ref = bg.cpu.elastic_filter(pos, rhs, opts=bf_opts)

    cpu_f = bg.cpu.ElasticFilter()
    fmm_opts = bg.ElasticFilterOptions(
        enabled=True, nu=0.2, fixed_radius=0.06,
        method=bg.ElasticFilterMethod.FAST_MULTIPOLE, theta=0.5, multipole_order=2, rebuild_interval=3,
    )
    out0 = cpu_f.apply(pos, rhs, opts=fmm_opts)
    rel_l2 = float(np.linalg.norm(out0 - ref) / np.linalg.norm(ref))
    assert rel_l2 < 5e-3
    assert cpu_f.stats().topology_builds == 1

    bh_opts = bg.ElasticFilterOptions(
        enabled=True, nu=0.2, fixed_radius=0.06,
        method=bg.ElasticFilterMethod.BARNES_HUT, theta=0.5, multipole_order=2,
    )
    out_bh = cpu_f.apply(pos, rhs, opts=bh_opts)
    assert float(np.linalg.norm(out_bh - ref) / np.linalg.norm(ref)) < 1e-2

    if bg.HAS_D3D12:
        ctx = bg.d3d12.Context()
        gf = bg.d3d12.GpuElasticFilter.create(ctx)
        gf.reserve(pos.shape[0])
        g_out0 = gf.apply(ctx, pos, rhs, opts=fmm_opts)
        assert float(np.linalg.norm(g_out0 - ref) / np.linalg.norm(ref)) < 5e-3
        g_out1 = gf.apply(ctx, pos, rhs, opts=fmm_opts)
        assert gf.stats().topology_builds == 1 and gf.stats().moment_refits == 2
        g_bh = gf.apply(ctx, pos, rhs, opts=bh_opts)
        assert float(np.linalg.norm(g_bh - ref) / np.linalg.norm(ref)) < 1e-2


def test_progress_and_gpu_pipeline():
    if not bg.HAS_D3D12:
        pytest.skip("D3D12 backend unavailable")

    ctx = bg.d3d12.Context()
    res = bg.Resolution(32, 32)

    # Simple triangle optimization scene
    tgt_pos = np.array(
        [[-0.4, -0.4, -2.0], [0.4, -0.4, -2.0], [0.0, 0.4, -2.0]],
        dtype=np.float32,
    )
    init_pos = np.array(
        [[-0.25, -0.45, -2.0], [0.55, -0.30, -2.0], [0.10, 0.55, -2.0]],
        dtype=np.float32,
    )
    idx = np.array([[0, 1, 2]], dtype=np.uint32)
    attr = np.array([[1.0, 0.2, 0.1], [0.2, 0.9, 0.3], [0.1, 0.4, 0.95]], dtype=np.float32)

    f = 1.0 / np.tan(0.8 * 0.5)
    zn, zf = 0.1, 10.0
    nf = 1.0 / (zn - zf)
    mvp = np.ascontiguousarray(
        np.array(
            [
                [f, 0.0, 0.0, 0.0],
                [0.0, f, 0.0, 0.0],
                [0.0, 0.0, (zf + zn) * nf, (2.0 * zf * zn) * nf],
                [0.0, 0.0, -1.0, 0.0],
            ],
            dtype=np.float32,
        ).T
    )

    g_tgt = bg.cpu.rasterize(tgt_pos, idx, mvp, res)
    img_tgt = bg.cpu.antialias(tgt_pos, idx, mvp, g_tgt, bg.cpu.interpolate(tgt_pos, idx, mvp, g_tgt, attr))

    opt = bg.d3d12.Optimizer(ctx, res, 3)
    opt.set_scene(init_pos, idx, attr, mvp)
    opt.set_target_image(img_tgt)
    opt.set_laplacian_options(bg.LaplacianRegularizerOptions(weight=0.05))

    seen = []

    def on_prog(snap):
        seen.append(snap.iteration)
        assert snap.positions.shape == (3, 3)
        assert snap.depth.shape == (32, 32)
        assert snap.image.shape == (32, 32, 3)
        assert snap.silhouette.shape == (32, 32)
        return snap.iteration < 4

    ropts = bg.d3d12.RunOptions(
        learning_rate=0.02,
        record_loss_history=True,
        record_loss_breakdown=True,
        measure_stage_timings=True,
        snapshot_interval=2,
        capture_positions=True,
        capture_depth=True,
        capture_image=True,
        capture_silhouette=True,
    )
    rr = opt.run_with_options(10, ropts, on_prog)
    assert rr.iterations_completed == 6
    assert seen == [1, 3, 5]
    assert rr.loss_history.shape == (6,)
    assert len(rr.loss_breakdown_history) == 6
    assert len(rr.stage_timings) > 0
    assert all(b.total >= 0.0 and abs((b.image + b.laplacian) - b.total) < 1e-5 for b in rr.loss_breakdown_history)

    d_map = opt.read_depth()
    i_map = opt.read_image()
    s_map = opt.read_silhouette()
    assert d_map.shape == (32, 32) and i_map.shape == (32, 32, 3) and s_map.shape == (32, 32)

    d_dep = bg.d3d12.DeviceBuffer.create(ctx, 32 * 32 * 4)
    d_tri = bg.d3d12.DeviceBuffer.create(ctx, 32 * 32 * 4)
    bg.d3d12.extract_depth_gpu(ctx, res, opt.geometry_buffer(), d_dep)
    bg.d3d12.extract_tri_id_gpu(ctx, res, opt.geometry_buffer(), d_tri)
    assert np.allclose(d_dep.download_f32(ctx).reshape(32, 32), d_map, atol=1e-5)
    assert int(d_tri.download_u32(ctx).max()) >= 1

    # Custom GPU stage callback (reset momentum first, then freeze positions via gradient clear)
    opt.reset_state()
    before = opt.read_positions()
    opt.set_gpu_stage_callback(
        bg.d3d12.GpuStageSlot.POST_BACKWARD,
        lambda c, b, _it: b.position_gradients.clear_zero(c),
    )
    opt.run(2, 0.05)
    after = opt.read_positions()
    assert np.allclose(after, before, atol=1e-7)
    opt.clear_all_gpu_stage_callbacks()


def test_fused_backward_and_direct_raster_ops():
    pos, idx, attr, mvp = _sample_triangle()
    mvp_persp = mvp.copy()
    mvp_persp[2, 3] = 1.0
    mvp_persp[3, 3] = 2.0
    res = (32, 32)
    dL_img = np.ones((32, 32, 3), dtype=np.float32) * 0.25
    dL_dep = np.ones((32, 32), dtype=np.float32) * 0.1

    for gmode in (bg.GeometryMode.SCREEN_BARYCENTRIC, bg.GeometryMode.RAY_PLANE):
        ropts_cpu = bg.RasterizeOptions(geometry_mode=gmode)
        geom_cpu = bg.cpu.rasterize(pos, idx, mvp_persp, res, ropts_cpu)
        gp_fused, ga_fused = bg.cpu.interpolate_rasterize_backward(
            pos, idx, mvp_persp, geom_cpu, attr, dL_img, dL_dep, return_attr_grad=True
        )
        ga_sep, g_uv, g_w = bg.cpu.interpolate_backward(pos, idx, mvp_persp, geom_cpu, attr, dL_img)
        gp_sep = bg.cpu.rasterize_backward(
            pos, idx, mvp_persp, geom_cpu, dL_d_uv=g_uv, dL_d_depth=dL_dep, dL_d_clip_w=g_w
        )
        np.testing.assert_allclose(gp_fused, gp_sep, atol=1e-5)
        np.testing.assert_allclose(ga_fused, ga_sep, atol=1e-5)

    if not bg.HAS_D3D12:
        pytest.skip("D3D12 backend not available")

    ctx = bg.d3d12.Context()
    geom = bg.cpu.rasterize(pos, idx, mvp, res)

    gp_c, ga_c = bg.cpu.interpolate_rasterize_backward(pos, idx, mvp, geom, attr, dL_img, dL_dep, return_attr_grad=True)
    gp_g, ga_g = bg.d3d12.interpolate_rasterize_backward(ctx, pos, idx, mvp, geom, attr, dL_img, dL_dep, return_attr_grad=True)
    np.testing.assert_allclose(gp_g, gp_c, atol=1e-4)
    np.testing.assert_allclose(ga_g, ga_c, atol=1e-4)

    d_pos = bg.d3d12.DeviceBuffer.from_numpy(ctx, pos)
    d_idx = bg.d3d12.DeviceBuffer.from_numpy(ctx, idx)
    gmesh = bg.d3d12.GpuMeshView(d_pos, d_idx, len(pos), len(idx))
    d_geom = bg.d3d12.DeviceBuffer.create(ctx, 32 * 32 * 16)
    d_dep = bg.d3d12.DeviceBuffer.create(ctx, 32 * 32 * 4)
    d_tri = bg.d3d12.DeviceBuffer.create(ctx, 32 * 32 * 4)
    d_dep_dual = bg.d3d12.DeviceBuffer.create(ctx, 32 * 32 * 4)
    d_tri_dual = bg.d3d12.DeviceBuffer.create(ctx, 32 * 32 * 4)

    ropts = bg.RasterizeOptions(fill_rule=bg.FillRule.TOP_LEFT, background_depth=1.0)
    bg.d3d12.rasterize_gpu(ctx, gmesh, mvp, res, d_geom, opts=ropts)
    bg.d3d12.pix2tri_gpu(ctx, gmesh, mvp, res, d_tri, opts=ropts)
    bg.d3d12.pix2depth_gpu(ctx, gmesh, mvp, res, d_dep, opts=ropts)
    bg.d3d12.extract_depth_and_tri_id_gpu(ctx, res, d_geom, d_dep_dual, d_tri_dual)
    np.testing.assert_array_equal(d_tri.download_u32(ctx), d_tri_dual.download_u32(ctx))
    np.testing.assert_allclose(d_dep.download_f32(ctx), d_dep_dual.download_f32(ctx), atol=1e-5)

    bg.d3d12.pix2depth_and_tri_gpu(ctx, gmesh, mvp, res, d_dep_dual, d_tri_dual, opts=ropts)
    np.testing.assert_array_equal(d_tri.download_u32(ctx), d_tri_dual.download_u32(ctx))
    np.testing.assert_allclose(d_dep.download_f32(ctx), d_dep_dual.download_f32(ctx), atol=1e-5)
    np.testing.assert_array_equal(d_tri.download_u32(ctx).reshape(res), bg.d3d12.pix2tri(ctx, pos, idx, mvp, res, ropts))
    np.testing.assert_allclose(d_dep.download_f32(ctx).reshape(res), bg.d3d12.pix2depth(ctx, pos, idx, mvp, res, ropts), atol=1e-5)


@pytest.mark.skipif(not bg.HAS_D3D12, reason="D3D12 backend unavailable")
def test_issue30_substeps_driver_version_and_zero_to_one_depth():
    # 1. AdapterInfo.driver_version (hardware tuple vs WARP None)
    adapters = bg.d3d12.enumerate_adapters()
    assert len(adapters) >= 1
    for a in adapters:
        if a.is_software:
            assert a.driver_version is None
        else:
            assert isinstance(a.driver_version, tuple) and len(a.driver_version) == 4

    warp_opts = bg.d3d12.ContextOptions()
    warp_opts.preference = bg.d3d12.AdapterPreference.ForceWarp
    warp_ctx = bg.d3d12.Context(warp_opts)
    assert warp_ctx.adapter_info.is_software
    assert warp_ctx.adapter_info.supports_barygrad
    assert warp_ctx.adapter_info.supports_wave_ops
    assert warp_ctx.adapter_info.supports_int64_shader_ops
    assert warp_ctx.adapter_info.driver_version is None

    fb_opts = bg.d3d12.ContextOptions()
    fb_opts.disable_group_shared_int64_atomics = True
    fb_ctx = bg.d3d12.Context(fb_opts)
    assert not fb_ctx.uses_group_shared_int64_atomics
    p_n, i_n, _, _ = _sample_triangle()
    gn = np.array([[0.3, -0.5, 0.7]], dtype=np.float32)
    np.testing.assert_allclose(
        bg.d3d12.tri_normals_backward(fb_ctx, p_n, i_n, gn),
        bg.cpu.tri_normals_backward(p_n, i_n, gn),
        atol=1e-5,
    )

    ctx = bg.d3d12.Context()
    pos, idx, attr, mvp = _sample_triangle()
    init_pos = pos.copy()
    init_pos[0, 0] += 0.12
    res = (32, 32)
    g_tgt = bg.cpu.rasterize(pos, idx, mvp, res)
    img_tgt = bg.cpu.antialias(pos, idx, mvp, g_tgt, bg.cpu.interpolate(pos, idx, mvp, g_tgt, attr))

    # 2. Validation and callbacks for Optimizer.update_substeps
    opt = bg.d3d12.Optimizer(ctx, res, 3)
    assert opt.update_substeps() == 1
    with pytest.raises(ValueError):
        opt.set_update_substeps(0)

    cfg = opt.pipeline_config()
    cfg.update_substeps = 0
    with pytest.raises(ValueError):
        opt.set_pipeline_config(cfg)

    cfg.update_substeps = 2
    cfg.optimizer_kind = bg.OptimizerKind.ADAM
    cfg.elastic_filter.enabled = True
    cfg.elastic_filter.method = bg.ElasticFilterMethod.BRUTE_FORCE
    cfg.elastic_filter.fixed_radius = 0.15
    opt.set_pipeline_config(cfg)
    assert opt.update_substeps() == 2
    assert opt.pipeline_config().update_substeps == 2

    opt.set_scene(init_pos, idx, attr, mvp)
    opt.set_target_image(img_tgt)

    seen_post = []
    seen_upd = []
    opt.set_gpu_stage_callback(
        bg.d3d12.GpuStageSlot.POST_BACKWARD,
        lambda _c, b, it: seen_post.append((it, b.substep, b.num_substeps)),
    )
    opt.set_gpu_stage_callback(
        bg.d3d12.GpuStageSlot.PARAMETER_UPDATE,
        lambda _c, b, it: seen_upd.append((it, b.substep, b.num_substeps)),
    )
    opt.run(2, 0.02)
    assert seen_post == [(0, 0, 2), (1, 0, 2)]
    assert seen_upd == [(0, 0, 2), (0, 1, 2), (1, 0, 2), (1, 1, 2)]
    opt.clear_all_gpu_stage_callbacks()

    # 3. DepthMapping.ZERO_TO_ONE + custom background_depth -> 0 loss with extract_depth at target
    ropts = bg.RasterizeOptions(depth_mapping=bg.DepthMapping.ZERO_TO_ONE, background_depth=1.0)
    g_z01 = bg.cpu.rasterize(pos, idx, mvp, res, ropts)
    dep_z01 = bg.cpu.extract_depth(g_z01)

    opt_d = bg.d3d12.Optimizer(ctx, res, 3)
    dcfg = bg.d3d12.OptimizerPipelineConfig()
    dcfg.loss.image.enabled = False
    dcfg.loss.image.weight = 0.0
    dcfg.loss.depth.enabled = True
    dcfg.loss.depth.weight = 1.0
    dcfg.loss.depth.foreground_only = False
    opt_d.set_pipeline_config(dcfg)
    opt_d.set_scene(pos, idx, attr, mvp, opts=ropts)
    opt_d.set_target_depth(dep_z01, 1.0)
    assert abs(opt_d.run(1, 0.0)) < 1e-6


def test_depth_peeling_and_torch_depth_peeler():
    peel_opts = bg.make_peel_rasterize_options()
    assert peel_opts.fill_rule == bg.FillRule.TOP_LEFT
    assert peel_opts.edge_epsilon == 0.0
    assert peel_opts.cull_mode == bg.CullMode.NONE

    pos = np.array(
        [
            [-0.75, -0.75, -0.3],
            [0.75, -0.75, -0.3],
            [0.75, 0.75, -0.3],
            [-0.75, 0.75, -0.3],
            [-0.35, -0.35, 0.25],
            [0.40, -0.30, 0.20],
            [0.0, 0.45, 0.30],
        ],
        dtype=np.float32,
    )
    idx = np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6]], dtype=np.uint32)
    mvp = bg.identity_mat4()
    res = (32, 32)

    layers = bg.cpu.rasterize_layers(pos, idx, mvp, res, 3, opts=peel_opts)
    assert len(layers) == 3
    assert np.all(layers[0].tri_id() <= 2)
    assert np.any(layers[1].tri_id() == 3)
    assert not np.any(layers[2].tri_id() != 0)

    peeler_cpu = bg.cpu.DepthPeeler.create(pos, idx, mvp, res, opts=peel_opts)
    for k in range(3):
        gk = peeler_cpu.next_layer()
        np.testing.assert_array_equal(gk.tri_id(), layers[k].tri_id())
        np.testing.assert_array_equal(gk.depth(), layers[k].depth())

    if bg.HAS_D3D12:
        ctx = bg.d3d12.Context()
        gpu_layers = bg.d3d12.rasterize_layers(ctx, pos, idx, mvp, res, 3, opts=peel_opts)
        for k in range(3):
            np.testing.assert_array_equal(gpu_layers[k].tri_id(), layers[k].tri_id())
            np.testing.assert_allclose(gpu_layers[k].depth(), layers[k].depth(), atol=1e-5)

        d_pos = bg.d3d12.DeviceBuffer.from_numpy(ctx, pos)
        d_idx = bg.d3d12.DeviceBuffer.from_numpy(ctx, idx)
        gm = bg.d3d12.GpuMeshView(d_pos, d_idx, pos.shape[0], idx.shape[0])
        out_bufs = [bg.d3d12.DeviceBuffer.create(ctx, 32 * 32 * 16) for _ in range(2)]
        bg.d3d12.rasterize_layers_gpu(ctx, gm, mvp, res, out_bufs, opts=peel_opts)
        np.testing.assert_array_equal(out_bufs[1].download_geometry(ctx, res, opts=peel_opts).tri_id(), layers[1].tri_id())

        # Incremental GPU peel sanity check mirroring DepthPeeler.__enter__ / rasterize_next_layer
        res_obj = bg.Resolution(res[0], res[1])
        n_pix = max(1, int(res_obj.num_pixels))
        inc_pos = bg.d3d12.DeviceBuffer.from_numpy(ctx, np.ascontiguousarray(pos, dtype=np.float32))
        inc_idx = bg.d3d12.DeviceBuffer.from_numpy(ctx, np.ascontiguousarray(idx, dtype=np.uint32))
        inc_gm = bg.d3d12.GpuMeshView(inc_pos, inc_idx, pos.shape[0], idx.shape[0])
        inc_geom = bg.d3d12.DeviceBuffer.create(ctx, n_pix * 16)
        inc_ping = [bg.d3d12.DeviceBuffer.create(ctx, n_pix * 8), bg.d3d12.DeviceBuffer.create(ctx, n_pix * 8)]
        bg.d3d12.rasterize_peel_layer_gpu(ctx, inc_gm, mvp, res, inc_geom, inc_ping[0], None, opts=peel_opts)
        np.testing.assert_array_equal(inc_geom.download_geometry(ctx, res, opts=peel_opts).tri_id(), layers[0].tri_id())
        bg.d3d12.rasterize_peel_layer_gpu(ctx, inc_gm, mvp, res, inc_geom, inc_ping[1], inc_ping[0], opts=peel_opts)
        np.testing.assert_array_equal(inc_geom.download_geometry(ctx, res, opts=peel_opts).tri_id(), layers[1].tri_id())

        gpu_layers_1d = bg.d3d12.rasterize_layers(
            ctx,
            np.ascontiguousarray(pos.reshape(-1), dtype=np.float32),
            np.ascontiguousarray(idx.reshape(-1), dtype=np.uint32),
            mvp,
            res,
            3,
            opts=peel_opts,
        )
        for k in range(3):
            np.testing.assert_array_equal(gpu_layers_1d[k].tri_id(), layers[k].tri_id())

    pos_1d = np.ascontiguousarray(pos.reshape(-1), dtype=np.float32)
    idx_1d = np.ascontiguousarray(idx.reshape(-1), dtype=np.uint32)
    layers_1d = bg.cpu.rasterize_layers(pos_1d, idx_1d, mvp, res, 3, opts=peel_opts)
    for k in range(3):
        np.testing.assert_array_equal(layers_1d[k].tri_id(), layers[k].tri_id())
        np.testing.assert_array_equal(layers_1d[k].depth(), layers[k].depth())
    peeler_cpu_1d = bg.cpu.DepthPeeler.create(pos_1d, idx_1d, mvp, res, opts=peel_opts)
    np.testing.assert_array_equal(peeler_cpu_1d.next_layer().tri_id(), layers[0].tri_id())
    g_1d = bg.cpu.rasterize_backward(pos_1d, idx_1d, mvp, layers[0], dL_d_depth=np.ones(res, dtype=np.float32))
    g_2d = bg.cpu.rasterize_backward(pos, idx, mvp, layers[0], dL_d_depth=np.ones(res, dtype=np.float32))
    np.testing.assert_allclose(g_1d, g_2d, atol=1e-6)

    try:
        import torch
        import barygrad.torch as bgt
    except ImportError:
        return

    def run_torch(d_ctx):
        t_pos = torch.tensor(pos, requires_grad=True)
        l_list, depths = bgt.rasterize_layers(t_pos, idx, mvp, res, 2, opts=peel_opts, ctx=d_ctx)
        assert depths.shape == (2, 32, 32)
        with pytest.raises(RuntimeError):
            bgt.DepthPeeler(t_pos, idx, mvp, res, opts=peel_opts, ctx=d_ctx).rasterize_next_layer()
        with bgt.DepthPeeler(t_pos, idx, mvp, res, opts=peel_opts, ctx=d_ctx) as peeler:
            g0, d0 = peeler.rasterize_next_layer()
            g1, d1 = peeler.rasterize_next_layer()
            np.testing.assert_array_equal(g0.tri_id(), l_list[0].tri_id())
            np.testing.assert_array_equal(g1.tri_id(), l_list[1].tri_id())
            assert torch.allclose(torch.stack([d0, d1], dim=0), depths)
        tgt_pos_shift = pos.copy()
        tgt_pos_shift[4:, 2] -= 0.08
        _, tgt_depths = bgt.rasterize_layers(torch.tensor(tgt_pos_shift), idx, mvp, res, 2, opts=peel_opts, ctx=d_ctx)
        loss = torch.nn.functional.mse_loss(depths, tgt_depths)
        loss.backward()
        assert t_pos.grad is not None and torch.any(t_pos.grad[4:] != 0)

        # Also accept 1D flattened positions (3 * V,) in DepthPeeler and rasterize_layers
        t_pos_1d = torch.tensor(pos.reshape(-1), requires_grad=True)
        _, depths_1d = bgt.rasterize_layers(t_pos_1d, idx, mvp, res, 2, opts=peel_opts, ctx=d_ctx)
        assert torch.allclose(depths_1d, depths.detach())
        with bgt.DepthPeeler(t_pos_1d, idx, mvp, res, opts=peel_opts, ctx=d_ctx) as peeler_1d:
            g1d_0, d1d_0 = peeler_1d.rasterize_next_layer()
            g1d_1, d1d_1 = peeler_1d.rasterize_next_layer()
            assert torch.allclose(torch.stack([d1d_0, d1d_1], dim=0), depths.detach())
            assert g1d_0.tri_id().shape == (32, 32)
            assert g1d_1.tri_id().shape == (32, 32)
            d1d_1.sum().backward()
            assert t_pos_1d.grad is not None and t_pos_1d.grad.shape == (pos.size,)

    run_torch(None)
    if bg.HAS_D3D12:
        run_torch(bg.d3d12.Context())


def test_elastic_component_isolation():
    # Two disconnected triangles close in 3D space; comp 0 has zero RHS so isolated filter stays strictly zero.
    pos = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.4, 0.0, 0.0],
            [0.0, 0.4, 0.0],
            [0.05, 0.05, 0.05],
            [0.45, 0.05, 0.05],
            [0.05, 0.45, 0.05],
            [0.9, 0.9, 0.0],  # isolated vertex (comp 2)
        ],
        dtype=np.float32,
    )
    idx = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.uint32)
    comp_mesh, nc_mesh = bg.cpu.extract_connected_components(pos, idx)
    comp_idx, nc_idx = bg.cpu.extract_connected_components(pos.shape[0], idx)
    csr = bg.cpu.build_graph_laplacian(pos.shape[0], idx)
    comp_csr, nc_csr = bg.cpu.extract_connected_components(csr)
    assert nc_mesh == 3 and nc_idx == 3 and nc_csr == 3
    np.testing.assert_array_equal(comp_mesh, np.array([0, 0, 0, 1, 1, 1, 2], dtype=np.uint32))
    np.testing.assert_array_equal(comp_idx, comp_mesh)
    np.testing.assert_array_equal(comp_csr, comp_mesh)

    rhs = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [1.0, -0.5, 0.25],
            [0.5, 0.25, -0.5],
            [-0.25, 1.0, 0.5],
            [0.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    opts = bg.ElasticFilterOptions(
        enabled=True,
        fixed_radius=0.5,
        method=bg.ElasticFilterMethod.BRUTE_FORCE,
        isolate_connected_components=True,
    )
    cpu_iso = bg.cpu.elastic_filter(pos, rhs, opts=opts, component_ids=comp_mesh)
    assert np.all(cpu_iso[:3] == 0.0)
    assert np.all(cpu_iso[6] == 0.0)
    ref_c1 = bg.cpu.elastic_filter(
        pos[3:6],
        rhs[3:6],
        opts=bg.ElasticFilterOptions(fixed_radius=0.5, method=bg.ElasticFilterMethod.BRUTE_FORCE),
    )
    np.testing.assert_allclose(cpu_iso[3:6], ref_c1, rtol=1e-5, atol=1e-6)

    with pytest.raises(ValueError):
        bg.cpu.elastic_filter(pos, rhs, opts=opts)

    if bg.HAS_D3D12:
        ctx = bg.d3d12.Context()
        gpu_iso = bg.d3d12.elastic_filter(ctx, pos, rhs, opts=opts, component_ids=comp_mesh)
        np.testing.assert_allclose(gpu_iso, cpu_iso, rtol=1e-5, atol=1e-6)

        res = bg.Resolution(16, 16)
        mvp = np.eye(4, dtype=np.float32)
        attr = np.ones((7, 3), dtype=np.float32)
        cfg = bg.d3d12.OptimizerPipelineConfig()
        cfg.elastic_filter = opts
        opt = bg.d3d12.Optimizer(ctx, res, 3)
        opt.set_pipeline_config(cfg)
        opt.set_scene(pos, idx, attr, mvp)
        opt.set_target_image(np.zeros((16, 16, 3), dtype=np.float32))
        opt.run(1, 0.01)
        opt.set_elastic_filter_components(np.zeros((7,), dtype=np.uint32))
        opt.run(1, 0.01)
        opt.set_elastic_filter_components(None)
        opt.run(1, 0.01)

    try:
        import torch
        import barygrad.torch as bgt
    except ImportError:
        return

    t_pos = torch.tensor(pos, requires_grad=True)
    y = bgt.elastic_grad_filter(t_pos, opts=opts, indices=idx)
    loss = (y[3:6] * torch.tensor(rhs[3:6])).sum()
    loss.backward()
    assert t_pos.grad is not None
    assert torch.all(t_pos.grad[:3] == 0.0)
    assert torch.all(t_pos.grad[6] == 0.0)


def test_optimizer_multilayer_peeling_and_over():
    if not bg.HAS_D3D12:
        pytest.skip("D3D12 backend is not enabled in this build")

    ctx = bg.d3d12.Context()
    res = bg.Resolution(24, 24)
    opts = bg.make_peel_rasterize_options()
    mvp = np.array(
        [
            [1.5, 0.0, 0.0, 0.0],
            [0.0, 1.5, 0.0, 0.0],
            [0.0, 0.0, -0.5, -0.2],
            [0.0, 0.0, -1.0, 2.5],
        ],
        dtype=np.float32,
    ).T.copy()

    # Two overlapping quads at distinct depths
    pos_tgt = np.array(
        [
            [-0.7, -0.7, 0.35],
            [0.7, -0.7, 0.35],
            [0.7, 0.7, 0.35],
            [-0.7, 0.7, 0.35],
            [-0.5, -0.5, -0.25],
            [0.5, -0.5, -0.25],
            [0.5, 0.5, -0.25],
            [-0.5, 0.5, -0.25],
        ],
        dtype=np.float32,
    )
    idx = np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]], dtype=np.uint32)
    attr = np.ones((8, 4), dtype=np.float32) * 0.5
    attr[:4, :3] = [0.8, 0.2, 0.1]
    attr[4:, :3] = [0.1, 0.8, 0.3]

    opt = bg.d3d12.Optimizer(ctx, res, 4)
    opt.set_scene(pos_tgt, idx, attr, mvp, opts)
    tgt_layers = opt.read_depth_layers(3)
    assert tgt_layers.shape == (3, 24, 24)

    pos_init = pos_tgt.copy()
    pos_init[4:, 2] -= 0.12
    opt.write_positions(pos_init)
    cfg = opt.pipeline_config()
    cfg.loss.image.enabled = False
    opt.set_pipeline_config(cfg)
    opt.set_target_depth_layers(tgt_layers, np.array([1.0, 0.5, 0.25], dtype=np.float32))
    assert opt.target_depth_layer_count() == 3

    ro = bg.d3d12.RunOptions(
        learning_rate=0.02,
        record_loss_history=True,
        snapshot_include_last=True,
        capture_depth=True,
        measure_stage_timings=True,
    )
    r = opt.run_with_options(4, ro)
    assert r.final_loss < float(r.loss_history[0])
    assert len(r.snapshots) == 1
    assert r.snapshots[0].num_depth_layers == 3
    assert r.snapshots[0].depth_layers.shape == (3, 24, 24)

    over = bg.OverCompositingOptions(
        enabled=True,
        num_layers=2,
        alpha_from_vertex_attr=True,
        background_color=[0.05, 0.1, 0.15, 1.0],
    )
    opt.set_over_compositing_options(over)
    assert opt.over_compositing_options().num_layers == 2
    img = opt.read_image()
    assert img.shape == (24, 24, 4)
    opt.set_target_image(np.zeros((24, 24, 4), dtype=np.float32))
    r2 = opt.run_with_options(2, bg.d3d12.RunOptions(learning_rate=0.01, record_loss_history=True))
    assert r2.final_loss <= float(r2.loss_history[0]) + 1e-5





