//! A `float` multiply fused into the addition it feeds, as a Mac's GPU compiler fuses one (juicebox).
//!
//! Measured black-box against a Mac VM (juicebox's `tools/gpu-precision`): Metal on a Mac computes a
//! `float` `a * b + c` whose multiply and add both carry `contract` (an undecorated SPIR-V pair here,
//! [`Contraction::Allowed`]) as one fused multiply-add, rounded once; a device's compiler may fuse it
//! too, or not (lavapipe's does not). This pass fuses it explicitly: an `OpFAdd` of 32-bit floats
//! (scalar or vector) whose first operand, or else its second, is an `OpFMul` of the same type, both
//! [`Contraction::Allowed`], the multiply read only there and defined earlier in the same block,
//! becomes `GLSL.std.450 Fma` of the multiply's operands and the other addend: the order LLVM's
//! combiner fuses in (its first operand first). An `OpFSub` likewise: `a*b - c` as `fma(a, b, -c)` and
//! `c - a*b` as `fma(-a, b, c)`, a negation (exact) added before it. The multiply, now unread, leaves the module
//! (`spirv::dead`). `half` alike (measured: a Mac fuses every single-use form in `half` too), as the
//! `float` fused multiply-add of the widened operands narrowed once to `half`.

use std::collections::HashMap;

use crate::budget::Meter;
use crate::error::{Error, InternalError, InternalKind};
use crate::spirv::ids::{BlockId, TypeId, Value};
use crate::spirv::ir::{
    BinOp, Contraction, ConvOp, Decl, GlslOp, Inst, InstNode, Type, TypedModule, UnOp, ValueDef, ValueOrigin,
};

fn invariant(detail: &str) -> Error {
    Error::Internal(InternalError::new(InternalKind::Invariant, detail))
}

/// The width of `v`'s float scalar or vector type in `m` (16 or 32), if it is one.
fn float_width(m: &TypedModule, v: Value) -> Option<u8> {
    let def = m.values.get(v.index())?;
    match m.types.get(def.ty) {
        Ok(Type::Float { width: w @ (16 | 32) }) => Some(*w),
        Ok(Type::Vector { elem, .. }) => match m.types.get(*elem) {
            Ok(Type::Float { width: w @ (16 | 32) }) => Some(*w),
            _ => None,
        },
        _ => None,
    }
}

/// How many lanes `v`'s type has: a vector's length, else 1.
fn lanes(m: &TypedModule, v: Value) -> u32 {
    match m.values.get(v.index()).map(|d| m.types.get(d.ty)) {
        Some(Ok(Type::Vector { len, .. })) => *len as u32,
        _ => 1,
    }
}

fn is_f32(m: &TypedModule, v: Value) -> bool {
    float_width(m, v) == Some(32)
}

/// Intern type `t`, declaring it when new (as `half_hold` does).
fn ty(m: &mut TypedModule, t: Type) -> Result<TypeId, Error> {
    let (id, fresh) = m.types.intern(t, &m.consts)?;
    if fresh {
        m.decls.push(Decl::Type(id));
    }
    Ok(id)
}

/// The 32-bit float form of 16-bit float scalar or vector type `t`.
fn widened(m: &mut TypedModule, t: TypeId) -> Result<TypeId, Error> {
    let w = match m.types.get(t)?.clone() {
        Type::Vector { len, .. } => {
            let f = ty(m, Type::Float { width: 32 })?;
            Type::Vector { elem: f, len }
        }
        _ => Type::Float { width: 32 },
    };
    ty(m, w)
}

/// Fuses `m`'s eligible multiply-add pairs (the module docs); answers how many.
pub fn contract(m: &mut TypedModule, meter: &mut Meter) -> Result<usize, Error> {
    // how many times each value is read, by any instruction, phi or terminator
    let mut reads: HashMap<Value, u32> = HashMap::new();
    for b in &m.blocks {
        for phi in &b.phis {
            for (v, _) in &phi.incoming {
                *reads.entry(*v).or_default() += 1;
            }
        }
        for n in &b.insts {
            n.inst.for_each_value(|v| *reads.entry(v).or_default() += 1);
        }
        b.term.for_each_value(|v| *reads.entry(v).or_default() += 1);
    }
    // the values that widen a `half` vector or scalar to `float`: value -> the `half` scalar type
    let mut widened_half: HashMap<Value, TypeId> = HashMap::new();
    // and the `half` each widens
    let mut widened_from: HashMap<Value, Value> = HashMap::new();
    for b in &m.blocks {
        for n in &b.insts {
            if let (Some(r), Inst::Convert { op: ConvOp::FConvert, a, .. }) = (n.result, &n.inst) {
                if float_width(m, r) == Some(32) && float_width(m, *a) == Some(16) {
                    let t = m.values[a.index()].ty;
                    let scalar = match m.types.get(t) {
                        Ok(Type::Vector { elem, .. }) => *elem,
                        _ => t,
                    };
                    widened_half.insert(r, scalar);
                    widened_from.insert(r, *a);
                }
            }
        }
    }
    // and what moves them, still `half`s held in `float`: a shuffle, extract or construct of widened halves
    loop {
        let mut grew = false;
        for b in &m.blocks {
            for n in &b.insts {
                let Some(r) = n.result else { continue };
                if widened_half.contains_key(&r) || float_width(m, r) != Some(32) {
                    continue;
                }
                let from: Option<TypeId> = match &n.inst {
                    // (only the operands a lane is taken from: the other may be any placeholder)
                    Inst::VectorShuffle { a, b: y, components } => {
                        let na = lanes(m, *a);
                        let from_a = components.iter().any(|&c| c < na);
                        let from_b = components.iter().any(|&c| c >= na && c != u32::MAX);
                        match (from_a.then(|| widened_half.get(a)), from_b.then(|| widened_half.get(y))) {
                            (Some(Some(&x)), Some(Some(&z))) if x == z => Some(x),
                            (Some(Some(&x)), None) => Some(x),
                            (None, Some(Some(&z))) => Some(z),
                            _ => None,
                        }
                    }
                    Inst::CompositeExtract { composite, .. } => widened_half.get(composite).copied(),
                    Inst::CompositeConstruct { parts } => {
                        let ts: Vec<Option<&TypeId>> = parts.iter().map(|p| widened_half.get(p)).collect();
                        match ts.first() {
                            Some(Some(&t)) if ts.iter().all(|x| x == &Some(&t)) => Some(t),
                            _ => None,
                        }
                    }
                    _ => None,
                };
                if let Some(t) = from {
                    widened_half.insert(r, t);
                    grew = true;
                }
            }
        }
        if !grew {
            break;
        }
    }
    // each scalar product's multiplies, by its operands' lanes (unordered; a widened `half` taken as the `half`
    // itself; a vector multiply is one product per lane, and a `dot`'s first product is lane 0's): a Mac's compiler
    // computes a product written twice once (a `half` one in `float` too: `half(float(a) * float(b))` is `a * b`
    // exactly), lane by lane, so that lane's product is read twice and its add is not fused (measured:
    // tools/gpu-precision ops and ops2: `a*b + c` fused in lanes y, z and w and not in x beside `dot(a, b)`)
    let source = |v: Value| -> Value { widened_from.get(&v).copied().unwrap_or(v) };
    let mut extract_of: HashMap<Value, (Value, u32)> = HashMap::new();
    for b in &m.blocks {
        for n in &b.insts {
            if let (Some(r), Inst::CompositeExtract { composite, indices }) = (n.result, &n.inst) {
                if indices.len() == 1 && lanes(m, *composite) > 1 {
                    extract_of.insert(r, (source(*composite), indices[0]));
                }
            }
        }
    }
    type Lane = (Value, u32);
    let lane_of = |v: Value| -> Lane { extract_of.get(&v).copied().unwrap_or((source(v), u32::MAX)) };
    let key = |x: Lane, y: Lane| if (x.0.index(), x.1) <= (y.0.index(), y.1) { (x, y) } else { (y, x) };
    let mut product_keys: HashMap<Value, Vec<(Lane, Lane)>> = HashMap::new();
    let mut products: HashMap<(Lane, Lane), u32> = HashMap::new();
    for b in &m.blocks {
        for n in &b.insts {
            let Some(r) = n.result else { continue };
            match &n.inst {
                Inst::Binary { op: BinOp::FMul, a, b: y, .. } if float_width(m, r).is_some() => {
                    let n_lanes = lanes(m, r);
                    let keys: Vec<(Lane, Lane)> = if n_lanes > 1 {
                        (0..n_lanes).map(|k| key((source(*a), k), (source(*y), k))).collect()
                    } else {
                        vec![key(lane_of(*a), lane_of(*y))]
                    };
                    for k in &keys {
                        *products.entry(*k).or_default() += 1;
                    }
                    product_keys.insert(r, keys);
                }
                Inst::Binary { op: BinOp::Dot, a, b: y, .. } if lanes(m, *a) > 1 => {
                    *products.entry(key((source(*a), 0), (source(*y), 0))).or_default() += 1;
                }
                _ => {}
            }
        }
    }
    // a multiply's lanes whose product is computed elsewhere too
    let shared_lanes = |r: Value| -> Vec<u32> {
        product_keys.get(&r).map_or(Vec::new(), |keys| {
            keys.iter().enumerate().filter(|(_, k)| products.get(*k).is_some_and(|&c| c > 1)).map(|(i, _)| i as u32).collect()
        })
    };
    // the values every reader of which narrows them to `half` (a `half` computed in `float`, then rounded)
    let mut narrowed_only: HashMap<Value, bool> = HashMap::new();
    for b in &m.blocks {
        for phi in &b.phis {
            for (v, _) in &phi.incoming {
                narrowed_only.insert(*v, false);
            }
        }
        for n in &b.insts {
            let narrows = matches!((n.result, &n.inst), (Some(r), Inst::Convert { op: ConvOp::FConvert, .. }) if float_width(m, r) == Some(16));
            n.inst.for_each_value(|v| {
                let e = narrowed_only.entry(v).or_insert(true);
                *e = *e && narrows;
            });
        }
        b.term.for_each_value(|v| {
            narrowed_only.insert(v, false);
        });
    }
    let mut fused = 0usize;
    for bi in 0..m.blocks.len() {
        // the block's contractable 32-bit multiplies read once: result -> operands
        let mut muls: HashMap<Value, (Value, Value, Vec<u32>)> = HashMap::new();
        let mut insts = std::mem::take(&mut m.blocks[bi].insts);
        // `a*b - c` beside `c - a*b` (the product read by just those two): a Mac computes the later as the negation of
        // the earlier, so the product is read once and fuses (measured: tools/gpu-precision ops2; -fma(a, b, -c) is
        // fma(-a, b, c) exactly, so which comes first doesn't matter)
        {
            let mut subs: HashMap<Value, Vec<(usize, Value, bool)>> = HashMap::new(); // product -> (index, other, product first)
            for (i, node) in insts.iter().enumerate() {
                if let (Some(_), Inst::Binary { op: BinOp::FSub, a, b, contract: Contraction::Allowed }) = (node.result, &node.inst) {
                    for (pv, other, first) in [(*a, *b, true), (*b, *a, false)] {
                        if reads.get(&pv) == Some(&2) {
                            subs.entry(pv).or_default().push((i, other, first));
                        }
                    }
                }
            }
            for (pv, list) in subs {
                let is_mul = insts.iter().any(|n| n.result == Some(pv) && matches!(n.inst, Inst::Binary { op: BinOp::FMul, contract: Contraction::Allowed, .. }));
                if !is_mul || list.len() != 2 || list[0].1 != list[1].1 || list[0].2 == list[1].2 {
                    continue;
                }
                let (first, later) = if list[0].0 < list[1].0 { (list[0].0, list[1].0) } else { (list[1].0, list[0].0) };
                let Some(earlier) = insts[first].result else { continue };
                insts[later].inst = Inst::Unary { op: UnOp::FNegate, a: earlier };
                reads.insert(pv, 1);
            }
        }
        let mut out = Vec::with_capacity(insts.len());
        for node in insts {
            let Some(result) = node.result else {
                out.push(node);
                continue;
            };
            match node.inst {
                Inst::Binary { op: BinOp::FMul, a, b, contract: Contraction::Allowed }
                    if reads.get(&result) == Some(&1)
                        && float_width(m, result).is_some()
                        && shared_lanes(result).len() < lanes(m, result) as usize =>
                {
                    muls.insert(result, (a, b, shared_lanes(result)));
                    out.push(node);
                }
                Inst::Binary { op: op @ (BinOp::FAdd | BinOp::FSub), a, b, contract: Contraction::Allowed }
                    if float_width(m, result).is_some() =>
                {
                    // (LLVM's combiner's order: the first operand's multiply first)
                    let pick = |v: Value| muls.get(&v).map(|(x, y, _)| (*x, *y));
                    let args = match (op, pick(a), pick(b)) {
                        // a*b + c, c + a*b
                        (BinOp::FAdd, Some((x, y)), _) => Some((a, [Some(x), Some(y)], b, false, false)),
                        (BinOp::FAdd, None, Some((x, y))) => Some((b, [Some(x), Some(y)], a, false, false)),
                        // a*b - c = fma(a, b, -c); c - a*b = fma(-a, b, c)
                        (BinOp::FSub, Some((x, y)), _) => Some((a, [Some(x), Some(y)], b, false, true)),
                        (BinOp::FSub, None, Some((x, y))) => Some((b, [Some(x), Some(y)], a, true, false)),
                        _ => None,
                    };
                    let Some((mul, [Some(x), Some(y)], addend, negate_x, negate_addend)) = args else {
                        out.push(node);
                        continue;
                    };
                    let unfused_lanes = muls.remove(&mul).map(|(_, _, l)| l).unwrap_or_default();
                    // the fused value: the result itself, or (some lanes' products shared) a vector those lanes are
                    // then replaced in, each its unfused add or subtract
                    let fused_value = if unfused_lanes.is_empty() {
                        result
                    } else {
                        let ty = m.values[result.index()].ty;
                        let n = Value::new(u32::try_from(m.values.len()).map_err(|_| invariant("value ids"))?);
                        m.values.push(ValueDef { ty, origin: ValueOrigin::Inst(BlockId::new(bi as u32)) });
                        n
                    };
                    let mut negated = |v: Value, out: &mut Vec<InstNode>| -> Result<Value, Error> {
                        let ty = m.values[v.index()].ty;
                        let n = Value::new(u32::try_from(m.values.len()).map_err(|_| invariant("value ids"))?);
                        m.values.push(ValueDef { ty, origin: ValueOrigin::Inst(BlockId::new(bi as u32)) });
                        out.push(InstNode { result: Some(n), inst: Inst::Unary { op: UnOp::FNegate, a: v } });
                        Ok(n)
                    };
                    let x = if negate_x { negated(x, &mut out)? } else { x };
                    let addend = if negate_addend { negated(addend, &mut out)? } else { addend };
                    if is_f32(m, result) {
                        out.push(InstNode {
                            result: Some(fused_value),
                            inst: Inst::Glsl {
                                op: GlslOp::Fma,
                                args: vec![x, y, addend].into_boxed_slice(),
                                contract: Contraction::Allowed,
                            },
                        });
                    } else {
                        // `half`: the `float` fused multiply-add of the widened operands (their product exact in
                        // `float`), narrowed once to `half`; a device's 16-bit `Fma` may round its multiply apart
                        // (lavapipe's does)
                        let half_ty = m.values[result.index()].ty;
                        let wide_ty = widened(m, half_ty)?;
                        let mut fresh = |out: &mut Vec<InstNode>, ty: TypeId, inst: Inst| -> Result<Value, Error> {
                            let n = Value::new(u32::try_from(m.values.len()).map_err(|_| invariant("value ids"))?);
                            m.values.push(ValueDef { ty, origin: ValueOrigin::Inst(BlockId::new(bi as u32)) });
                            out.push(InstNode { result: Some(n), inst });
                            Ok(n)
                        };
                        let widen = |v: Value| Inst::Convert { op: ConvOp::FConvert, a: v, contract: Contraction::Allowed };
                        let wx = fresh(&mut out, wide_ty, widen(x))?;
                        let wy = fresh(&mut out, wide_ty, widen(y))?;
                        let wc = fresh(&mut out, wide_ty, widen(addend))?;
                        let f = fresh(&mut out, wide_ty, Inst::Glsl {
                            op: GlslOp::Fma,
                            args: vec![wx, wy, wc].into_boxed_slice(),
                            contract: Contraction::Allowed,
                        })?;
                        // exact (`NoContraction`): a compiler would fold its widening's round trip away (Mesa's
                        // `~f2f32(f2f16(a))`) and the sum would reach a store unrounded
                        out.push(InstNode {
                            result: Some(fused_value),
                            inst: Inst::Convert { op: ConvOp::FConvert, a: f, contract: Contraction::Forbidden },
                        });
                    }
                    if !unfused_lanes.is_empty() {
                        let vec_ty = m.values[result.index()].ty;
                        let elem_ty = match m.types.get(vec_ty)? {
                            Type::Vector { elem, .. } => *elem,
                            _ => return Err(invariant("a multiply's shared lanes in a scalar")),
                        };
                        let mut cur = fused_value;
                        for (i, &k) in unfused_lanes.iter().enumerate() {
                            let mut fresh = |out: &mut Vec<InstNode>, ty: TypeId, inst: Inst| -> Result<Value, Error> {
                                let n = Value::new(u32::try_from(m.values.len()).map_err(|_| invariant("value ids"))?);
                                m.values.push(ValueDef { ty, origin: ValueOrigin::Inst(BlockId::new(bi as u32)) });
                                out.push(InstNode { result: Some(n), inst });
                                Ok(n)
                            };
                            let lane = |v: Value| Inst::CompositeExtract { composite: v, indices: vec![k].into_boxed_slice() };
                            let la = fresh(&mut out, elem_ty, lane(a))?;
                            let lb = fresh(&mut out, elem_ty, lane(b))?;
                            // the multiply (still defined) read in this lane: rounded, then added; the add kept apart
                            let l = fresh(&mut out, elem_ty, Inst::Binary { op, a: la, b: lb, contract: Contraction::Forbidden })?;
                            let insert = Inst::CompositeInsert { object: l, composite: cur, indices: vec![k].into_boxed_slice() };
                            if i + 1 == unfused_lanes.len() {
                                out.push(InstNode { result: Some(result), inst: insert });
                            } else {
                                cur = fresh(&mut out, vec_ty, insert)?;
                            }
                        }
                    }
                    fused += 1;
                }
                Inst::Binary { op: BinOp::Dot, a, b, .. } if float_width(m, result).is_some() => {
                    // `half`s: a `half` result, or a `float` one of widened `half`s (a `half` held in `float`)
                    let half_ty = if float_width(m, result) == Some(16) {
                        Some(m.values[result.index()].ty)
                    } else {
                        // (and the result rounded to `half` by every reader: a `float` dot of converted `half`s stays one)
                        match (widened_half.get(&a), widened_half.get(&b)) {
                            (Some(&ha), Some(&hb)) if ha == hb && narrowed_only.get(&result) == Some(&true) => Some(ha),
                            _ => None,
                        }
                    };
                    dot_chain(m, bi, &mut out, result, a, b, half_ty)?;
                    fused += 1;
                }
                _ => out.push(node),
            }
        }
        m.blocks[bi].insts = out;
    }
    // every narrowing to `half` exact (`NoContraction`): a `half` the module computed in `float` and rounded keeps its
    // rounding (a compiler folds an inexact `f2f32(f2f16(a))` to `a`, Mesa's `~f2f32(f2f16(a))`, and the value then
    // reaches a render target's store, which rounds toward zero, or the next operation, unrounded)
    for bi in 0..m.blocks.len() {
        for ni in 0..m.blocks[bi].insts.len() {
            let n = &m.blocks[bi].insts[ni];
            if let (Some(r), Inst::Convert { op: ConvOp::FConvert, a, contract: Contraction::Allowed }) = (n.result, &n.inst) {
                if float_width(m, r) == Some(16) && float_width(m, *a) == Some(32) {
                    let a = *a;
                    m.blocks[bi].insts[ni].inst = Inst::Convert { op: ConvOp::FConvert, a, contract: Contraction::Forbidden };
                }
            }
        }
    }
    if fused > 0 {
        crate::spirv::dead::remove_dead_keeping(m, &[], meter)?;
    }
    Ok(fused)
}

/// A new value of type `ty` defined by `inst`, appended to `out` (in block `bi`).
fn fresh(m: &mut TypedModule, bi: usize, out: &mut Vec<InstNode>, ty: TypeId, inst: Inst) -> Result<Value, Error> {
    let n = Value::new(u32::try_from(m.values.len()).map_err(|_| invariant("value ids"))?);
    m.values.push(ValueDef { ty, origin: ValueOrigin::Inst(BlockId::new(bi as u32)) });
    out.push(InstNode { result: Some(n), inst });
    Ok(n)
}

/// `OpDot` as a Mac's GPU computes `dot` (measured: tools/gpu-precision, float and half alike):
/// `fma(x3, y3, fma(x2, y2, fma(x1, y1, x0 * y0)))`, each step rounded once to the operands' width. Computed in `float`
/// from the lanes (widened when `half`); when `half_ty` names the `half` scalar type (the operands are `half`s, held
/// widened or not), each step is narrowed to it. `result` (`half` or `float`) is defined last.
fn dot_chain(
    m: &mut TypedModule,
    bi: usize,
    out: &mut Vec<InstNode>,
    result: Value,
    a: Value,
    b: Value,
    half_ty: Option<TypeId>,
) -> Result<(), Error> {
    let res_ty = m.values[result.index()].ty;
    let (lanes, elem_ty) = match m.types.get(m.values[a.index()].ty)?.clone() {
        Type::Vector { len, elem } => (len as u32, elem),
        _ => (1, m.values[a.index()].ty),
    };
    let wide = ty(m, Type::Float { width: 32 })?;
    let elem_half = matches!(m.types.get(elem_ty)?, Type::Float { width: 16 });
    let conv = |v: Value| Inst::Convert { op: ConvOp::FConvert, a: v, contract: Contraction::Allowed };
    // a narrowing to `half` read back as `float`: exact (`NoContraction`), or a compiler folds the round trip away
    // (Mesa's `~f2f32(f2f16(a))` -> `a`) and the step is not rounded
    let narrow = |v: Value| Inst::Convert { op: ConvOp::FConvert, a: v, contract: Contraction::Forbidden };
    // the operands' lanes, in `float`
    let mut xs = Vec::new();
    for v in [a, b] {
        let mut l = Vec::new();
        for i in 0..lanes {
            let e = if lanes == 1 {
                v
            } else {
                fresh(m, bi, out, elem_ty, Inst::CompositeExtract { composite: v, indices: vec![i].into_boxed_slice() })?
            };
            l.push(if elem_half { fresh(m, bi, out, wide, conv(e))? } else { e });
        }
        xs.push(l);
    }
    // each step: its `float` value, narrowed to `half` and back when the operands are `half`s
    let mut acc: Option<Value> = None;
    for i in 0..lanes as usize {
        let inst = match acc {
            None => Inst::Binary { op: BinOp::FMul, a: xs[0][i], b: xs[1][i], contract: Contraction::Forbidden },
            Some(c) => Inst::Glsl { op: GlslOp::Fma, args: vec![xs[0][i], xs[1][i], c].into_boxed_slice(), contract: Contraction::Allowed },
        };
        let last = i + 1 == lanes as usize;
        let step = if last && half_ty.is_none() && res_ty == wide {
            out.push(InstNode { result: Some(result), inst });
            return Ok(());
        } else {
            fresh(m, bi, out, wide, inst)?
        };
        match half_ty {
            Some(h) => {
                if last && res_ty == h {
                    out.push(InstNode { result: Some(result), inst: narrow(step) });
                    return Ok(());
                }
                let hv = fresh(m, bi, out, h, narrow(step))?;
                if last {
                    out.push(InstNode { result: Some(result), inst: conv(hv) });
                    return Ok(());
                }
                acc = Some(fresh(m, bi, out, wide, conv(hv))?);
            }
            None => acc = Some(step),
        }
    }
    Err(invariant("a dot of no lanes"))
}
