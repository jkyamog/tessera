//! CUDA parity tests for grouped MXFP8 and NVFP4 MoE GEMM.

use tessera_gpukit::backend::{Backend, picked};
use tessera_graph::DimName::{Experts, Ffn, Hidden, Rows, TopK};
use tessera_graph::{Act, DType, Dim, EntryKind, Graph, Placement, Port, Role, TensorType};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, F32_FORM, named};
use tessera_lower::{Device, Knobs, Pins, Recipe, Source, Weight, lower};
use tessera_rules as _;
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};
use tessera_trace::{Model, PathSeg};

fn trace_grouped_moe(fused: bool, ep: bool, exps: u64, topk: u64, n: u64, k: u64) -> Graph {
    let dims = vec![
        Dim::bounded(Rows, 64),
        Dim::fixed(Experts, exps),
        Dim::fixed(TopK, topk),
        Dim::fixed(Hidden, k),
        Dim::fixed(Ffn, n),
    ];
    let m = Model::new(dims);
    let mut w_ty = TensorType::new([Experts, Ffn, Hidden], DType::F32);
    if ep {
        w_ty.placement = Placement::Split { axis: 0, groups: 0 };
    }
    let wg = m.weight(&[PathSeg::Field("w_gate".into())], w_ty.clone());
    let io = [
        (Role::Tokens, TensorType::new([Rows, Hidden], DType::F32)),
        (Role::Picks, TensorType::new([Rows, TopK], DType::U32)),
    ]
    .map(|(role, ty)| Port { role, ty });
    let ins = m.entry_many(EntryKind::Forward, &io);
    let x = ins[0].scale(1.0);
    let g = x.matmul_rows(&wg.gather(&ins[1]));
    let y = if fused {
        let wu = m.weight(&[PathSeg::Field("w_up".into())], w_ty);
        let u = x.matmul_rows(&wu.gather(&ins[1]));
        g.act(Act::Silu).mul(&u)
    } else {
        g
    };
    m.finish([(Role::Logits, &y)])
}

#[test]
fn grouped_mxfp8_cuda_parity() {
    let Some(settings) = (picked() == Some(Backend::Cuda))
        .then(|| runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda)))
        .flatten()
    else {
        return;
    };
    let (exps, topk, n, rows) = (8usize, 4usize, 128usize, 64usize);
    let probe = lower(
        &trace_grouped_moe(false, false, exps as u64, topk as u64, n as u64, 128),
        0,
        &[(Rows, rows as u64)],
        &Device::guess(&settings),
    )
    .unwrap();
    let plat = open(probe, &settings).unwrap().platform();

    let mut rng = Noise(0x910F_8A32);
    let id_vec: Vec<u32> = (0..rows * topk)
        .map(|i| ((i * 5 + i / 3) % exps) as u32)
        .collect();
    let ids = Tensor::u32(vec![rows, topk], id_vec);

    // Partial slab, multi-slab tail (MXFP8), and NVFP4.
    for (form_name, want_def, ks) in [
        ("mxfp8", "PBF16_W_FORM 1", &[128usize, 288][..]),
        ("nvfp4", "PBF16_W_FORM 2", &[128usize][..]),
    ] {
        let w_form = named(form_name).unwrap();
        for &k in ks {
            let x_f32: Vec<f32> = (0..rows * k).map(|_| rng.draw() * 0.5).collect();
            let x_bf16 = Tensor::f32(vec![rows, k], BF16_FORM.unpack_all(&BF16_FORM.pack(&x_f32)));
            let x_f32_t = Tensor::f32(vec![rows, k], x_f32);

            let mut pack_exp = || {
                let vals: Vec<f32> = (0..exps * n * k).map(|_| rng.draw() * 0.25).collect();
                let raw = w_form.pack(&vals);
                let t = Tensor::f32(vec![exps, n, k], w_form.unpack_all(&raw));
                (raw, t)
            };
            let (wg_raw, wg_ref) = pack_exp();
            let (wu_raw, wu_ref) = pack_exp();

            for fused in [false, true] {
                let g =
                    trace_grouped_moe(fused, false, exps as u64, topk as u64, n as u64, k as u64);
                let ref_w = if fused {
                    vec![wg_ref.clone(), wu_ref.clone()]
                } else {
                    vec![wg_ref.clone()]
                };
                for (act, out, x_t) in [
                    (BF16_FORM, BF16_FORM, &x_bf16),
                    (F32_FORM, F32_FORM, &x_f32_t),
                ] {
                    for spec in ["picked_bf16:bm=64", "picked_bf16:bm=128"] {
                        let mut knobs = Knobs::default();
                        knobs.parse(spec).unwrap();
                        let recipe = Recipe {
                            shape: knobs,
                            ..Recipe::default()
                        };
                        let pins = Pins::all(w_form).activations(act).outputs(out);
                        let dev = Device::default()
                            .on(plat.clone())
                            .with(&recipe)
                            .pinned(pins)
                            .favoring("picked_bf16");
                        let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
                        let gemm = plan
                            .steps
                            .iter()
                            .rev()
                            .find(|s| s.rule == "picked_bf16")
                            .expect("selects picked_bf16");
                        let Source::Fixed { text, .. } = gemm.kernel.source() else {
                            panic!("expected fixed source");
                        };
                        assert!(text[Backend::Cuda].contains(want_def));
                        let mut rt = open(plan, &settings).unwrap();
                        rt.load_weight(0, &Weight::Packed(w_form, wg_raw.clone()))
                            .unwrap();
                        if fused {
                            rt.load_weight(1, &Weight::Packed(w_form, wu_raw.clone()))
                                .unwrap();
                        }
                        let ins = [x_t.clone(), ids.clone()];
                        let views: Vec<_> = ins.iter().map(Tensor::view).collect();
                        let got = rt.run(&views).unwrap().remove(0);
                        let exp = run(&g, &ref_w, 0, &ins).unwrap().remove(0);
                        let (gv, ev) = (got.floats().unwrap(), exp.floats().unwrap());
                        let max_abs = max_abs_diff(gv, ev);
                        let cos = cosine_f32(gv, ev);
                        assert!(
                            max_abs < 3e-2 && cos > 0.9999,
                            "w={form_name} k={k} fused={fused} act={} spec={spec}: max_abs={max_abs} cos={cos}",
                            act.name()
                        );
                    }
                }
            }
        }
    }

    // EP axis-0 split lowers each rank to picked_bf16.
    let nvfp4 = named("nvfp4").unwrap();
    let g = trace_grouped_moe(true, true, exps as u64, topk as u64, n as u64, 128);
    for rank in 0u32..2 {
        let pins = Pins::all(nvfp4).activations(BF16_FORM).outputs(BF16_FORM);
        let dev = Device::default()
            .on(plat.clone())
            .pinned(pins)
            .ranked(vec![0, 0])
            .as_rank(rank);
        let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
        assert!(plan.steps.iter().any(|s| s.rule == "picked_bf16"));
    }
}
